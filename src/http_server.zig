//! Lightweight pure-Zig OpenAI-compatible HTTP/1.1 + SSE Server (`trihelix serve`).
//!
//! Zero external dependencies — binds directly over Windows WinSock2 (`ws2_32`) or Linux POSIX sockets and serves:
//!   - `GET  /health`              -> liveness & engine telemetry
//!   - `GET  /v1/models`           -> OpenAI model listing (`qwen4-35b-a3b`)
//!   - `POST /v1/chat/completions` -> OpenAI Chat Completions (`stream: true` SSE & `stream: false` JSON)
//!     with multi-turn ChatML, automatic exact prefix caching, CORS for web UIs,
//!     and native Qwen `<tool_call>` <-> OpenAI `tool_calls` translation!

const std = @import("std");
const hrx = @import("hrx.zig");
const tok_mod = @import("tokenizer.zig");
const qwen4_mtp = @import("qwen4_mtp.zig");
const inkling2_npu = @import("inkling2_npu.zig");
const inkling2_dflash2 = @import("inkling2_dflash2.zig");
const hymt_npu = @import("hymt_npu.zig");
const lfm3_npu = @import("lfm3_npu.zig");
const kev_npu = @import("kev_npu.zig");
const clef_npu = @import("clef_npu.zig");
const nemotron_npu = @import("nemotron_npu.zig");
const cascade3_npu = @import("cascade3_npu.zig");
const cascade3_dflash2 = @import("cascade3_dflash2.zig");
const embedding_gemma2 = @import("embedding_gemma2.zig");
const sampling = @import("sampling.zig");
const xdna_fmt = @import("xdna_format.zig");

const ws = if (hrx.is_windows) struct {
    pub const SOCKET = usize;
    pub const INVALID_SOCKET: SOCKET = std.math.maxInt(SOCKET);
    pub const AF_INET: i32 = 2;
    pub const SOCK_STREAM: i32 = 1;
    pub const IPPROTO_TCP: i32 = 6;
    pub const TCP_NODELAY: i32 = 0x0001;
    pub const SOL_SOCKET: i32 = 0xFFFF;
    pub const SO_REUSEADDR: i32 = 0x0004;
    pub const SO_RCVTIMEO: i32 = 0x1006;

    pub const WSAData = extern struct {
        wVersion: u16,
        wHighVersion: u16,
        iMaxSockets: u16,
        iMaxUdpDg: u16,
        lpVendorInfo: ?[*]u8,
        szDescription: [257]u8,
        szSystemStatus: [129]u8,
    };

    pub const SockAddrIn = extern struct {
        sin_family: u16,
        sin_port: u16,
        sin_addr: [4]u8,
        sin_zero: [8]u8 = @splat(0),
    };

    pub extern "ws2_32" fn WSAStartup(wVersionRequested: u16, lpWSAData: *WSAData) callconv(.winapi) i32;
    pub extern "ws2_32" fn WSACleanup() callconv(.winapi) i32;
    pub extern "ws2_32" fn socket(af: i32, sock_type: i32, protocol: i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn setsockopt(s: SOCKET, level: i32, optname: i32, optval: [*]const u8, optlen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn bind(s: SOCKET, addr: *const SockAddrIn, namelen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn listen(s: SOCKET, backlog: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn accept(s: SOCKET, addr: ?*SockAddrIn, addrlen: ?*i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn connect(s: SOCKET, addr: *const SockAddrIn, namelen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn getsockname(s: SOCKET, addr: *SockAddrIn, namelen: *i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn recv(s: SOCKET, buf: [*]u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn send(s: SOCKET, buf: [*]const u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn closesocket(s: SOCKET) callconv(.winapi) i32;
    pub extern "ws2_32" fn shutdown(s: SOCKET, how: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn htons(hostshort: u16) callconv(.winapi) u16;
    pub extern "ws2_32" fn ioctlsocket(s: SOCKET, cmd: i32, argp: *u32) callconv(.winapi) i32;
    pub extern "ws2_32" fn WSAGetLastError() callconv(.winapi) i32;
} else if (hrx.is_linux) struct {
    pub const SOCKET = i32;
    pub const INVALID_SOCKET: SOCKET = -1;
    pub const AF_INET: i32 = 2;
    pub const SOCK_STREAM: i32 = 1;
    pub const IPPROTO_TCP: i32 = 6;
    pub const TCP_NODELAY: i32 = 1;
    pub const SOL_SOCKET: i32 = 1;
    pub const SO_REUSEADDR: i32 = 2;
    pub const SO_RCVTIMEO: i32 = 20;
    pub const MSG_PEEK: i32 = 0x2;
    pub const MSG_DONTWAIT: i32 = 0x40;
    pub const MSG_NOSIGNAL: i32 = 0x4000;

    pub const TimeVal = extern struct {
        tv_sec: i64,
        tv_usec: i64,
    };

    pub const WSAData = extern struct { unused: u32 = 0 };

    pub const SockAddrIn = extern struct {
        sin_family: u16,
        sin_port: u16,
        sin_addr: [4]u8,
        sin_zero: [8]u8 = @splat(0),
    };

    extern "c" fn socket(af: c_int, sock_type: c_int, protocol: c_int) c_int;
    extern "c" fn setsockopt(s: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
    extern "c" fn bind(s: c_int, addr: *const SockAddrIn, namelen: u32) c_int;
    extern "c" fn listen(s: c_int, backlog: c_int) c_int;
    extern "c" fn accept(s: c_int, addr: ?*SockAddrIn, addrlen: ?*u32) c_int;
    extern "c" fn connect(s: c_int, addr: *const SockAddrIn, namelen: u32) c_int;
    extern "c" fn getsockname(s: c_int, addr: *SockAddrIn, namelen: *u32) c_int;
    extern "c" fn recv(s: c_int, buf: [*]u8, len: usize, flags: c_int) isize;
    extern "c" fn send(s: c_int, buf: [*]const u8, len: usize, flags: c_int) isize;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn shutdown(s: c_int, how: c_int) c_int;
    extern "c" fn signal(sig: c_int, handler: usize) usize;

    pub fn WSAStartup(_: u16, _: *WSAData) i32 {
        // Ignore SIGPIPE process-wide on Linux so dropped SSE clients never terminate the server.
        _ = signal(13, 1); // SIGPIPE = 13, SIG_IGN = 1
        return 0;
    }
    pub fn WSACleanup() i32 {
        return 0;
    }
    pub fn htons(hostshort: u16) u16 {
        return std.mem.nativeToBig(u16, hostshort);
    }
    pub fn closesocket(s: SOCKET) i32 {
        return @intCast(close(@intCast(s)));
    }
    pub fn shutdownWrap(s: SOCKET, how: i32) i32 {
        return @intCast(shutdown(@intCast(s), @intCast(how)));
    }
    pub fn socketWrap(af: i32, sock_type: i32, protocol: i32) SOCKET {
        return @intCast(socket(@intCast(af), @intCast(sock_type), @intCast(protocol)));
    }
    pub fn setsockoptWrap(s: SOCKET, level: i32, optname: i32, optval: [*]const u8, optlen: i32) i32 {
        return @intCast(setsockopt(@intCast(s), @intCast(level), @intCast(optname), @ptrCast(optval), @intCast(optlen)));
    }
    pub fn bindWrap(s: SOCKET, addr: *const SockAddrIn, namelen: i32) i32 {
        return @intCast(bind(@intCast(s), addr, @intCast(namelen)));
    }
    pub fn listenWrap(s: SOCKET, backlog: i32) i32 {
        return @intCast(listen(@intCast(s), @intCast(backlog)));
    }
    pub fn acceptWrap(s: SOCKET, addr: ?*SockAddrIn, addrlen: ?*i32) SOCKET {
        var alen: u32 = if (addrlen) |p| @intCast(p.*) else 0;
        const r = accept(@intCast(s), addr, if (addrlen != null) &alen else null);
        if (addrlen) |p| p.* = @intCast(alen);
        return @intCast(r);
    }
    pub fn connectWrap(s: SOCKET, addr: *const SockAddrIn, namelen: i32) i32 {
        return @intCast(connect(@intCast(s), addr, @intCast(namelen)));
    }
    pub fn getsocknameWrap(s: SOCKET, addr: *SockAddrIn, namelen: *i32) i32 {
        var alen: u32 = @intCast(namelen.*);
        const r = getsockname(@intCast(s), addr, &alen);
        namelen.* = @intCast(alen);
        return @intCast(r);
    }
    pub fn recvWrap(s: SOCKET, buf: [*]u8, len: i32, flags: i32) i32 {
        return @intCast(recv(@intCast(s), buf, @intCast(len), @intCast(flags)));
    }
    pub fn sendWrap(s: SOCKET, buf: [*]const u8, len: i32, flags: i32) i32 {
        return @intCast(send(@intCast(s), buf, @intCast(len), @intCast(flags | MSG_NOSIGNAL)));
    }
    pub fn lastError() i32 {
        return @intCast(std.c._errno().*);
    }
} else struct {};

fn sockCreate(af: i32, st: i32, proto: i32) ws.SOCKET {
    return if (comptime hrx.is_windows) ws.socket(af, st, proto) else ws.socketWrap(af, st, proto);
}
fn sockSetOpt(s: ws.SOCKET, level: i32, optname: i32, optval: [*]const u8, optlen: i32) i32 {
    return if (comptime hrx.is_windows) ws.setsockopt(s, level, optname, optval, optlen) else ws.setsockoptWrap(s, level, optname, optval, optlen);
}
fn sockBind(s: ws.SOCKET, addr: *const ws.SockAddrIn, namelen: i32) i32 {
    return if (comptime hrx.is_windows) ws.bind(s, addr, namelen) else ws.bindWrap(s, addr, namelen);
}
fn sockListen(s: ws.SOCKET, backlog: i32) i32 {
    return if (comptime hrx.is_windows) ws.listen(s, backlog) else ws.listenWrap(s, backlog);
}
fn sockAccept(s: ws.SOCKET, addr: ?*ws.SockAddrIn, addrlen: ?*i32) ws.SOCKET {
    return if (comptime hrx.is_windows) ws.accept(s, addr, addrlen) else ws.acceptWrap(s, addr, addrlen);
}
fn sockRecv(s: ws.SOCKET, buf: [*]u8, len: i32, flags: i32) i32 {
    return if (comptime hrx.is_windows) ws.recv(s, buf, len, flags) else ws.recvWrap(s, buf, len, flags);
}
fn sockSend(s: ws.SOCKET, buf: [*]const u8, len: i32, flags: i32) i32 {
    return if (comptime hrx.is_windows) ws.send(s, buf, len, flags) else ws.sendWrap(s, buf, len, flags);
}
fn sockShutdownWrite(s: ws.SOCKET) void {
    if (comptime hrx.is_windows) {
        _ = ws.shutdown(s, 1);
    } else if (comptime hrx.is_linux) {
        _ = ws.shutdownWrap(s, 1);
    }
}

pub const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const DEFAULT_RECV_TIMEOUT_MS: u32 = 30_000;
pub const DEFAULT_MAX_CLIENT_THREADS: u32 = 64;

pub fn setSocketRecvTimeoutMs(sock: WinSocket, timeout_ms: u32) void {
    if (comptime hrx.is_windows) {
        var tv: u32 = timeout_ms;
        _ = sockSetOpt(sock, ws.SOL_SOCKET, ws.SO_RCVTIMEO, std.mem.asBytes(&tv).ptr, @sizeOf(u32));
    } else if (comptime hrx.is_linux) {
        var tv = ws.TimeVal{
            .tv_sec = @intCast(timeout_ms / 1000),
            .tv_usec = @intCast((timeout_ms % 1000) * 1000),
        };
        _ = sockSetOpt(sock, ws.SOL_SOCKET, ws.SO_RCVTIMEO, @ptrCast(&tv), @sizeOf(ws.TimeVal));
    }
}

fn isSocketClosed(sock: WinSocket) bool {
    if (comptime hrx.is_windows) {
        var nb: u32 = 1;
        _ = ws.ioctlsocket(sock, @bitCast(@as(u32, 0x8004667E)), &nb); // FIONBIO = 1
        var buf: [1]u8 = undefined;
        const n = ws.recv(sock, &buf, 1, 0x2); // MSG_PEEK = 0x2
        const err = if (n < 0) ws.WSAGetLastError() else 0;
        var blk: u32 = 0;
        _ = ws.ioctlsocket(sock, @bitCast(@as(u32, 0x8004667E)), &blk); // FIONBIO = 0
        if (n == 0) return true; // Graceful FIN from client
        if (n < 0 and err != 10035) return true; // Error other than WSAEWOULDBLOCK
        return false;
    } else if (comptime hrx.is_linux) {
        var buf: [1]u8 = undefined;
        const n = sockRecv(sock, &buf, 1, ws.MSG_PEEK | ws.MSG_DONTWAIT);
        if (n == 0) return true; // Graceful FIN from client
        if (n < 0) {
            const err = ws.lastError();
            if (err != 11 and err != 4) return true; // Not EAGAIN/EWOULDBLOCK (11) or EINTR (4)
        }
        return false;
    } else {
        return false;
    }
}

fn writeStdout(s: []const u8) void {
    if (comptime hrx.is_supported) {
        if (hrx.win.GetStdHandle(hrx.win.STD_OUTPUT_HANDLE)) |h| {
            var w: hrx.win.DWORD = 0;
            _ = hrx.win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
        }
    }
}

fn logf(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeStdout(s);
}

/// Set by `TRIHELIX_DEBUG_REQUESTS=1`. Dumps each raw request body and raw model output
/// into `trihelix-debug/req-<N>.request.json` and `req-<N>.output.txt` for debugging tool calls.
var g_debug_requests: bool = false;

fn debugDump(req_num: u64, suffix: []const u8, data: []const u8) void {
    if (comptime !hrx.is_supported) return;
    if (!g_debug_requests) return;
    if (comptime hrx.is_windows) {
        const k32 = struct {
            extern "kernel32" fn CreateDirectoryA(path: [*:0]const u8, sa: ?*anyopaque) callconv(.winapi) hrx.win.BOOL;
        };
        _ = k32.CreateDirectoryA("trihelix-debug", null);
    } else if (comptime hrx.is_linux) {
        const posix_fs = struct {
            extern "c" fn mkdir(path: [*:0]const u8, mode: u32) c_int;
        };
        _ = posix_fs.mkdir("trihelix-debug", 0o755);
    }
    var nb: [128]u8 = @splat(0);
    const nm = std.fmt.bufPrint(nb[0..127], "trihelix-debug{c}req-{d}.{s}", .{ hrx.path_sep, req_num, suffix }) catch return;
    nb[nm.len] = 0;
    const name: [*:0]const u8 = @ptrCast(&nb);
    const h = hrx.win.CreateFileA(name, hrx.win.GENERIC_WRITE, hrx.win.FILE_SHARE_READ, null, hrx.win.CREATE_ALWAYS, hrx.win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(h) == hrx.win.INVALID_HANDLE_VALUE) return;
    defer _ = hrx.win.CloseHandle(h);
    var off: usize = 0;
    while (off < data.len) {
        var w: hrx.win.DWORD = 0;
        const n: hrx.win.DWORD = @intCast(@min(data.len - off, 1 << 20));
        if (hrx.win.WriteFile(h, data.ptr + off, n, &w, null) == 0 or w == 0) break;
        off += w;
    }
}

fn readEnvBool(name: [*:0]const u8, default_val: bool) bool {
    var buf: [32]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default_val;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn readEnvUsize(name: [*:0]const u8, default_val: usize) usize {
    var buf: [32]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10) catch default_val;
}

fn readEnvF32(name: [*:0]const u8, default_val: f32) f32 {
    var buf: [32]u8 = undefined;
    const s = hrx.getEnvCompat(name, &buf) orelse return default_val;
    return std.fmt.parseFloat(f32, s) catch default_val;
}

fn jsonAsF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub fn appendJsonEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x08 => try out.appendSlice(a, "\\b"),
            0x0C => try out.appendSlice(a, "\\f"),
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

pub const ParsedToolCall = struct {
    name: []u8,
    arguments: []u8,

    pub fn deinit(self: *ParsedToolCall, a: std.mem.Allocator) void {
        a.free(self.name);
        a.free(self.arguments);
    }
};

pub const ParsedCompletion = struct {
    clean_text: []u8,
    tool_calls: []ParsedToolCall,

    pub fn deinit(self: *ParsedCompletion, a: std.mem.Allocator) void {
        a.free(self.clean_text);
        for (self.tool_calls) |*tc| tc.deinit(a);
        a.free(self.tool_calls);
    }
};

/// Parse Qwen3-Coder / Qwen4 XML `<function=NAME><parameter=KEY>VAL</parameter></function>` inside `<tool_call>`.
fn parseQwenXmlToolCall(a: std.mem.Allocator, body: []const u8) !?ParsedToolCall {
    const fn_tag = "<function=";
    const fn_start = std.mem.indexOf(u8, body, fn_tag) orelse return null;
    const name_start = fn_start + fn_tag.len;
    const name_end = std.mem.indexOfScalarPos(u8, body, name_start, '>') orelse return null;
    const fn_name = std.mem.trim(u8, body[name_start..name_end], " \t\r\n");
    if (fn_name.len == 0) return null;

    var args: std.ArrayList(u8) = .empty;
    errdefer args.deinit(a);
    try args.append(a, '{');

    var p_pos = name_end + 1;
    var p_count: usize = 0;
    const p_open = "<parameter=";
    const p_close = "</parameter>";
    while (std.mem.indexOfPos(u8, body, p_pos, p_open)) |ps| {
        const k_start = ps + p_open.len;
        const k_end = std.mem.indexOfScalarPos(u8, body, k_start, '>') orelse break;
        const key = std.mem.trim(u8, body[k_start..k_end], " \t\r\n");
        const v_start = k_end + 1;
        const v_end = std.mem.indexOfPos(u8, body, v_start, p_close) orelse body.len;
        var val = body[v_start..v_end];
        if (std.mem.startsWith(u8, val, "\r\n")) val = val[2..] else if (std.mem.startsWith(u8, val, "\n")) val = val[1..];
        if (std.mem.endsWith(u8, val, "\r\n")) val = val[0 .. val.len - 2] else if (std.mem.endsWith(u8, val, "\n")) val = val[0 .. val.len - 1];

        if (p_count > 0) try args.append(a, ',');
        try appendJsonEscaped(a, &args, key);
        try args.append(a, ':');
        // Preserve valid JSON primitives/objects/arrays; JSON-escape plain strings
        const trimmed_v = std.mem.trim(u8, val, " \t\r\n");
        const is_json_lit = (trimmed_v.len > 0 and (trimmed_v[0] == '{' or trimmed_v[0] == '[' or
            std.mem.eql(u8, trimmed_v, "true") or std.mem.eql(u8, trimmed_v, "false") or std.mem.eql(u8, trimmed_v, "null")));
        if (is_json_lit) {
            if (std.json.parseFromSlice(std.json.Value, a, trimmed_v, .{})) |chk| {
                chk.deinit();
                try args.appendSlice(a, trimmed_v);
            } else |_| {
                try appendJsonEscaped(a, &args, val);
            }
        } else {
            try appendJsonEscaped(a, &args, val);
        }
        p_count += 1;
        p_pos = if (v_end + p_close.len <= body.len) v_end + p_close.len else body.len;
    }
    try args.append(a, '}');

    return .{
        .name = try a.dupe(u8, fn_name),
        .arguments = try args.toOwnedSlice(a),
    };
}

/// Extract any `<tool_call>{...}</tool_call>` or Qwen4 XML `<tool_call><function=...></tool_call>` blocks
/// into OpenAI `tool_calls`, returning the remaining prose in `clean_text`.
pub fn parseToolCalls(a: std.mem.Allocator, raw_text: []const u8) !ParsedCompletion {
    var clean: std.ArrayList(u8) = .empty;
    errdefer clean.deinit(a);
    var calls: std.ArrayList(ParsedToolCall) = .empty;
    errdefer {
        for (calls.items) |*tc| tc.deinit(a);
        calls.deinit(a);
    }

    const open_tag = "<tool_call>";
    const close_tag = "</tool_call>";
    var i: usize = 0;
    while (i < raw_text.len) {
        if (std.mem.indexOfPos(u8, raw_text, i, open_tag)) |start| {
            try clean.appendSlice(a, raw_text[i..start]);
            const body_start = start + open_tag.len;
            const end_opt = std.mem.indexOfPos(u8, raw_text, body_start, close_tag);
            const body_end = end_opt orelse raw_text.len;
            const json_body = std.mem.trim(u8, raw_text[body_start..body_end], " \t\r\n");

            if (std.json.parseFromSlice(std.json.Value, a, json_body, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    const obj = parsed.value.object;
                    if (obj.get("name")) |nv| {
                        if (nv == .string) {
                            const name_dup = try a.dupe(u8, nv.string);
                            errdefer a.free(name_dup);
                            var arg_buf: std.ArrayList(u8) = .empty;
                            errdefer arg_buf.deinit(a);
                            if (obj.get("arguments") orelse obj.get("parameters")) |av| {
                                if (av == .string) {
                                    try arg_buf.appendSlice(a, av.string);
                                } else {
                                    const s = try std.json.Stringify.valueAlloc(a, av, .{});
                                    defer a.free(s);
                                    try arg_buf.appendSlice(a, s);
                                }
                            } else {
                                try arg_buf.appendSlice(a, "{}");
                            }
                            try calls.append(a, .{ .name = name_dup, .arguments = try arg_buf.toOwnedSlice(a) });
                        }
                    }
                }
            } else |_| {
                if (try parseQwenXmlToolCall(a, json_body)) |xml_tc| {
                    try calls.append(a, xml_tc);
                } else {
                    // Unrecognized content inside <tool_call>: preserve raw text cleanly
                    try clean.appendSlice(a, raw_text[start .. if (end_opt) |e| e + close_tag.len else raw_text.len]);
                }
            }
            i = if (end_opt) |e| e + close_tag.len else raw_text.len;
        } else {
            try clean.appendSlice(a, raw_text[i..]);
            break;
        }
    }

    var trimmed = std.mem.trim(u8, clean.items, " \t\r\n");
    // Bare JSON tool-call fallback (e.g. `{"name":"fn","arguments":{...}}` or `<|python_tag|>{...}`)
    if (calls.items.len == 0 and trimmed.len >= 2) {
        var bare = trimmed;
        if (std.mem.startsWith(u8, bare, "<|python_tag|>")) {
            bare = std.mem.trim(u8, bare["<|python_tag|>".len..], " \t\r\n");
        }
        if (bare.len >= 2 and bare[0] == '{' and bare[bare.len - 1] == '}') {
            if (std.json.parseFromSlice(std.json.Value, a, bare, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    const obj = parsed.value.object;
                    if (obj.get("name")) |nv| {
                        const arg_val_opt = obj.get("arguments") orelse obj.get("parameters");
                        if (nv == .string and nv.string.len > 0 and arg_val_opt != null and arg_val_opt.? == .object) {
                            const name_dup = try a.dupe(u8, nv.string);
                            errdefer a.free(name_dup);
                            const args_s = try std.json.Stringify.valueAlloc(a, arg_val_opt.?, .{});
                            errdefer a.free(args_s);
                            try calls.append(a, .{ .name = name_dup, .arguments = args_s });
                            trimmed = "";
                        }
                    }
                }
            } else |_| {}
        }
    }
    if (calls.items.len > 0) {
        if (std.mem.eql(u8, trimmed, "<tool_calls>") or
            std.mem.eql(u8, trimmed, "</tool_calls>") or
            std.mem.eql(u8, trimmed, "<tool_ calls>"))
        {
            trimmed = "";
        }
    }
    const final_clean = try a.dupe(u8, trimmed);
    clean.deinit(a);
    return .{
        .clean_text = final_clean,
        .tool_calls = try calls.toOwnedSlice(a),
    };
}

pub const OwnedMessage = struct {
    role: []u8,
    content: []u8,
};

pub const ParsedRequest = struct {
    model: []u8,
    messages: []OwnedMessage,
    max_tokens: usize,
    stream: bool,
    has_tools: bool,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    repeat_penalty: ?f32 = null,
    return_token_ids: bool = false,
    no_drafts: bool = false,
    enable_thinking: ?bool = null,
    stop_seqs: [][]u8,

    pub fn deinit(self: *ParsedRequest, a: std.mem.Allocator) void {
        a.free(self.model);
        for (self.messages) |m| {
            a.free(m.role);
            a.free(m.content);
        }
        a.free(self.messages);
        for (self.stop_seqs) |s| a.free(s);
        a.free(self.stop_seqs);
    }
};

fn extractContentText(a: std.mem.Allocator, val: std.json.Value, out: *std.ArrayList(u8)) !void {
    switch (val) {
        .string => |s| try out.appendSlice(a, s),
        .array => |arr| {
            for (arr.items) |part| {
                if (part == .object) {
                    if (part.object.get("text")) |tv| {
                        if (tv == .string) try out.appendSlice(a, tv.string);
                    }
                } else if (part == .string) {
                    try out.appendSlice(a, part.string);
                }
            }
        },
        else => {},
    }
}

/// Parse an OpenAI `/v1/chat/completions` JSON request body cleanly (handles string & multi-part content,
/// `tools` injection into Qwen `<tools>` system format, `tool_calls` history, `max_tokens`/`max_completion_tokens`, `stop`, and `stream`).
pub fn parseOpenAiRequest(a: std.mem.Allocator, body: []const u8) !ParsedRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRequest;
    const root = parsed.value.object;

    const model_str = if (root.get("model")) |mv| (if (mv == .string) mv.string else "qwen4-35b-a3b") else "qwen4-35b-a3b";
    const model = try a.dupe(u8, model_str);
    errdefer a.free(model);

    var stream = false;
    if (root.get("stream")) |sv| {
        if (sv == .bool) stream = sv.bool;
    }

    var max_tokens: usize = readEnvUsize("TRIHELIX_MAX_TOKENS", 16384);
    if (root.get("max_completion_tokens") orelse root.get("max_tokens")) |mtv| {
        if (mtv == .integer and mtv.integer > 0) max_tokens = @intCast(mtv.integer);
    }
    const req_temp: ?f32 = if (root.get("temperature")) |tv| jsonAsF32(tv) else null;
    const req_top_p: ?f32 = if (root.get("top_p")) |pv| jsonAsF32(pv) else null;
    const req_rep: ?f32 = if (root.get("repetition_penalty") orelse root.get("repeat_penalty")) |rv| jsonAsF32(rv) else null;
    var return_token_ids = false;
    if (root.get("return_token_ids") orelse root.get("return_tokens")) |rtv| {
        if (rtv == .bool) return_token_ids = rtv.bool;
    }
    var no_drafts = false;
    if (root.get("no_drafts")) |ndv| {
        if (ndv == .bool) no_drafts = ndv.bool;
    }
    var enable_thinking: ?bool = null;
    if (root.get("enable_thinking")) |etv| {
        if (etv == .bool) enable_thinking = etv.bool;
    } else if (root.get("chat_template_kwargs")) |ctv| {
        if (ctv == .object) {
            if (ctv.object.get("enable_thinking")) |etv| {
                if (etv == .bool) enable_thinking = etv.bool;
            }
        }
    }

    var stop_list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (stop_list.items) |s| a.free(s);
        stop_list.deinit(a);
    }
    if (root.get("stop")) |stv| {
        switch (stv) {
            .string => |s| if (s.len > 0) try stop_list.append(a, try a.dupe(u8, s)),
            .array => |arr| {
                for (arr.items) |item| {
                    if (item == .string and item.string.len > 0) try stop_list.append(a, try a.dupe(u8, item.string));
                }
            },
            else => {},
        }
    }

    // Build optional Qwen `<tools>` system prompt block when OpenAI `tools` are provided!
    var tools_prompt: std.ArrayList(u8) = .empty;
    defer tools_prompt.deinit(a);
    var has_tools = false;
    if (root.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            has_tools = true;
            try tools_prompt.appendSlice(a, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (tv.array.items) |tool_item| {
                const ts = try std.json.Stringify.valueAlloc(a, tool_item, .{});
                defer a.free(ts);
                try tools_prompt.appendSlice(a, ts);
                try tools_prompt.append(a, '\n');
            }
            try tools_prompt.appendSlice(a, "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
        }
    }

    var msgs: std.ArrayList(OwnedMessage) = .empty;
    errdefer {
        for (msgs.items) |m| {
            a.free(m.role);
            a.free(m.content);
        }
        msgs.deinit(a);
    }

    const raw_msgs = root.get("messages") orelse return error.MissingMessages;
    if (raw_msgs != .array or raw_msgs.array.items.len == 0) return error.MissingMessages;

    var injected_tools = false;
    for (raw_msgs.array.items, 0..) |mval, idx| {
        if (mval != .object) continue;
        const mobj = mval.object;
        const role_s = if (mobj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";

        var cbuf: std.ArrayList(u8) = .empty;
        errdefer cbuf.deinit(a);
        if (mobj.get("content")) |cv| try extractContentText(a, cv, &cbuf);

        // Preserve prior assistant tool_calls in Qwen `<tool_call>` format
        if (std.mem.eql(u8, role_s, "assistant")) {
            if (mobj.get("tool_calls")) |tcv| {
                if (tcv == .array) {
                    for (tcv.array.items) |tc| {
                        if (tc != .object) continue;
                        if (tc.object.get("function")) |fv| {
                            if (fv == .object) {
                                const fn_name = if (fv.object.get("name")) |n| (if (n == .string) n.string else "") else "";
                                const fn_args = if (fv.object.get("arguments")) |ag| (if (ag == .string) ag.string else "{}") else "{}";
                                if (cbuf.items.len > 0) try cbuf.append(a, '\n');
                                try cbuf.appendSlice(a, "<tool_call>\n{\"name\": ");
                                try appendJsonEscaped(a, &cbuf, fn_name);
                                try cbuf.appendSlice(a, ", \"arguments\": ");
                                try cbuf.appendSlice(a, if (fn_args.len > 0) fn_args else "{}");
                                try cbuf.appendSlice(a, "}\n</tool_call>");
                            }
                        }
                    }
                }
            }
        }

        if (idx == 0 and has_tools and std.mem.eql(u8, role_s, "system")) {
            try cbuf.appendSlice(a, tools_prompt.items);
            injected_tools = true;
        }
        try msgs.append(a, .{
            .role = try a.dupe(u8, role_s),
            .content = try cbuf.toOwnedSlice(a),
        });
    }

    if (has_tools and !injected_tools) {
        const sys_msg = OwnedMessage{
            .role = try a.dupe(u8, "system"),
            .content = try a.dupe(u8, std.mem.trim(u8, tools_prompt.items, "\n")),
        };
        try msgs.insert(a, 0, sys_msg);
    }

    return .{
        .model = model,
        .messages = try msgs.toOwnedSlice(a),
        .max_tokens = max_tokens,
        .stream = stream,
        .has_tools = has_tools,
        .temperature = req_temp,
        .top_p = req_top_p,
        .repeat_penalty = req_rep,
        .return_token_ids = return_token_ids,
        .no_drafts = no_drafts,
        .enable_thinking = enable_thinking,
        .stop_seqs = try stop_list.toOwnedSlice(a),
    };
}

/// Exact longest suffix of `buf` (`0 <= k < mark.len`) that is a strict prefix of `mark`.
/// Lets SSE streaming hold back 0 bytes on normal prose instead of a fixed window.
pub fn partialMatchSingle(buf: []const u8, mark: []const u8) usize {
    if (buf.len == 0 or mark.len <= 1) return 0;
    var k: usize = @min(buf.len, mark.len - 1);
    while (k > 0) : (k -= 1) {
        if (std.mem.eql(u8, buf[buf.len - k ..], mark[0..k])) return k;
    }
    return 0;
}

/// Exact longest suffix of `buf` that is a strict prefix of any stop sequence in `marks`.
pub fn partialMatchTailLen(buf: []const u8, marks: []const []const u8) usize {
    var best: usize = 0;
    for (marks) |m| {
        best = @max(best, partialMatchSingle(buf, m));
    }
    return best;
}

/// Parse an Anthropic `/v1/messages` or `/v1/messages/count_tokens` JSON body into TriHelix's
/// unified `ParsedRequest` so Claude Code and Anthropic SDKs work directly on Qwen4 and Cascade-3.
pub fn parseAnthropicRequest(a: std.mem.Allocator, body: []const u8, is_count_tokens: bool) !ParsedRequest {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRequest;
    const root = parsed.value.object;

    const model_str = if (root.get("model")) |mv| (if (mv == .string) mv.string else "trihelix") else "trihelix";
    const model = try a.dupe(u8, model_str);
    errdefer a.free(model);

    var stream = false;
    if (root.get("stream")) |sv| {
        if (sv == .bool) stream = sv.bool;
    }

    var max_tokens: usize = readEnvUsize("TRIHELIX_MAX_TOKENS", 4096);
    if (root.get("max_tokens")) |mtv| {
        if (mtv == .integer and mtv.integer > 0) max_tokens = @intCast(mtv.integer);
    } else if (!is_count_tokens) {
        max_tokens = 4096;
    }

    const req_temp: ?f32 = if (root.get("temperature")) |tv| jsonAsF32(tv) else null;
    const req_top_p: ?f32 = if (root.get("top_p")) |pv| jsonAsF32(pv) else null;
    var enable_thinking: ?bool = null;
    if (root.get("thinking")) |thv| {
        if (thv == .object) {
            if (thv.object.get("type")) |tt| {
                if (tt == .string) {
                    if (std.mem.eql(u8, tt.string, "enabled") or std.mem.eql(u8, tt.string, "adaptive")) {
                        enable_thinking = true;
                    } else if (std.mem.eql(u8, tt.string, "disabled")) {
                        enable_thinking = false;
                    }
                }
            }
        }
    }

    var stop_list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (stop_list.items) |s| a.free(s);
        stop_list.deinit(a);
    }
    if (root.get("stop_sequences")) |stv| {
        if (stv == .array) {
            for (stv.array.items) |item| {
                if (item == .string and item.string.len > 0) try stop_list.append(a, try a.dupe(u8, item.string));
            }
        }
    }

    var tool_choice_none = false;
    if (root.get("tool_choice")) |tcv| {
        if (tcv == .object) {
            if (tcv.object.get("type")) |tt| {
                if (tt == .string and std.mem.eql(u8, tt.string, "none")) tool_choice_none = true;
            }
        }
    }

    var tools_prompt: std.ArrayList(u8) = .empty;
    defer tools_prompt.deinit(a);
    var has_tools = false;
    if (!tool_choice_none) {
        if (root.get("tools")) |tv| {
            if (tv == .array and tv.array.items.len > 0) {
                var added_any = false;
                for (tv.array.items) |titem| {
                    if (titem != .object) continue;
                    const tobj = titem.object;
                    const tname = if (tobj.get("name")) |nv| (if (nv == .string) nv.string else continue) else continue;
                    const schema = tobj.get("input_schema") orelse continue;
                    if (!added_any) {
                        has_tools = true;
                        added_any = true;
                        try tools_prompt.appendSlice(a, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                    }
                    try tools_prompt.appendSlice(a, "{\"type\":\"function\",\"function\":{\"name\":");
                    try appendJsonEscaped(a, &tools_prompt, tname);
                    if (tobj.get("description")) |dv| {
                        if (dv == .string and dv.string.len > 0) {
                            try tools_prompt.appendSlice(a, ",\"description\":");
                            try appendJsonEscaped(a, &tools_prompt, dv.string);
                        }
                    }
                    try tools_prompt.appendSlice(a, ",\"parameters\":");
                    const sch_s = try std.json.Stringify.valueAlloc(a, schema, .{});
                    defer a.free(sch_s);
                    try tools_prompt.appendSlice(a, sch_s);
                    try tools_prompt.appendSlice(a, "}}\n");
                }
                if (added_any) {
                    try tools_prompt.appendSlice(a, "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
                }
            }
        }
    }

    var msgs: std.ArrayList(OwnedMessage) = .empty;
    errdefer {
        for (msgs.items) |m| {
            a.free(m.role);
            a.free(m.content);
        }
        msgs.deinit(a);
    }

    var sys_buf: std.ArrayList(u8) = .empty;
    errdefer sys_buf.deinit(a);
    if (root.get("system")) |sv| try extractContentText(a, sv, &sys_buf);
    if (has_tools) {
        if (sys_buf.items.len == 0) {
            try sys_buf.appendSlice(a, std.mem.trim(u8, tools_prompt.items, "\n"));
        } else {
            try sys_buf.appendSlice(a, tools_prompt.items);
        }
    }
    if (sys_buf.items.len > 0) {
        try msgs.append(a, .{
            .role = try a.dupe(u8, "system"),
            .content = try sys_buf.toOwnedSlice(a),
        });
    } else {
        sys_buf.deinit(a);
    }

    const raw_msgs = root.get("messages") orelse return error.MissingMessages;
    if (raw_msgs != .array or raw_msgs.array.items.len == 0) return error.MissingMessages;

    for (raw_msgs.array.items) |mval| {
        if (mval != .object) continue;
        const mobj = mval.object;
        const role_s = if (mobj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        const content_v = mobj.get("content") orelse continue;

        var cbuf: std.ArrayList(u8) = .empty;
        errdefer cbuf.deinit(a);
        switch (content_v) {
            .string => |s| try cbuf.appendSlice(a, s),
            .array => |arr| {
                for (arr.items) |part| {
                    if (part != .object) continue;
                    const pobj = part.object;
                    const kind = if (pobj.get("type")) |kv| (if (kv == .string) kv.string else "") else "";
                    if (std.mem.eql(u8, kind, "text")) {
                        if (pobj.get("text")) |tv| {
                            if (tv == .string) {
                                if (cbuf.items.len > 0) try cbuf.append(a, '\n');
                                try cbuf.appendSlice(a, tv.string);
                            }
                        }
                    } else if (std.mem.eql(u8, kind, "tool_use")) {
                        const fn_name = if (pobj.get("name")) |nv| (if (nv == .string) nv.string else continue) else continue;
                        const fn_in = pobj.get("input") orelse std.json.Value{ .object = std.json.ObjectMap.empty };
                        const in_s = try std.json.Stringify.valueAlloc(a, fn_in, .{});
                        defer a.free(in_s);
                        if (cbuf.items.len > 0) try cbuf.append(a, '\n');
                        try cbuf.appendSlice(a, "<tool_call>\n{\"name\": ");
                        try appendJsonEscaped(a, &cbuf, fn_name);
                        try cbuf.appendSlice(a, ", \"arguments\": ");
                        try cbuf.appendSlice(a, in_s);
                        try cbuf.appendSlice(a, "}\n</tool_call>");
                    } else if (std.mem.eql(u8, kind, "tool_result")) {
                        var tbuf: std.ArrayList(u8) = .empty;
                        errdefer tbuf.deinit(a);
                        if (pobj.get("content")) |trc| try extractContentText(a, trc, &tbuf);
                        try msgs.append(a, .{
                            .role = try a.dupe(u8, "tool"),
                            .content = try tbuf.toOwnedSlice(a),
                        });
                    }
                }
            },
            else => {},
        }
        if (cbuf.items.len > 0) {
            try msgs.append(a, .{
                .role = try a.dupe(u8, role_s),
                .content = try cbuf.toOwnedSlice(a),
            });
        } else {
            cbuf.deinit(a);
        }
    }

    if (msgs.items.len == 0) return error.MissingMessages;

    return .{
        .model = model,
        .messages = try msgs.toOwnedSlice(a),
        .max_tokens = max_tokens,
        .stream = stream,
        .has_tools = has_tools,
        .temperature = req_temp,
        .top_p = req_top_p,
        .enable_thinking = enable_thinking,
        .stop_seqs = try stop_list.toOwnedSlice(a),
    };
}

fn mapAnthropicStopReason(has_tc: bool, matched_stop: ?[]const u8, finish_reason: []const u8) []const u8 {
    if (has_tc) return "tool_use";
    if (matched_stop != null) return "stop_sequence";
    if (std.mem.eql(u8, finish_reason, "length")) return "max_tokens";
    return "end_turn";
}

/// Build an Anthropic `/v1/messages` non-streaming JSON response (supports `thinking`, `text`,
/// `tool_use` with raw JSON object `input`, and `cache_read_input_tokens`).
pub fn buildAnthropicMessageJson(
    a: std.mem.Allocator,
    msg_id: []const u8,
    model: []const u8,
    reasoning: []const u8,
    text: []const u8,
    tool_calls: []const ParsedToolCall,
    req_num: u64,
    stop_reason: []const u8,
    stop_seq: ?[]const u8,
    input_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) ![]u8 {
    var jb: std.ArrayList(u8) = .empty;
    errdefer jb.deinit(a);
    try jb.appendSlice(a, "{\"id\":\"");
    try jb.appendSlice(a, msg_id);
    try jb.appendSlice(a, "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    try appendJsonEscaped(a, &jb, model);
    try jb.appendSlice(a, ",\"content\":[");
    var n_blocks: usize = 0;
    if (reasoning.len > 0) {
        try jb.appendSlice(a, "{\"type\":\"thinking\",\"thinking\":");
        try appendJsonEscaped(a, &jb, reasoning);
        try jb.append(a, '}');
        n_blocks += 1;
    }
    if (text.len > 0 or (tool_calls.len == 0 and n_blocks == 0)) {
        if (n_blocks > 0) try jb.append(a, ',');
        try jb.appendSlice(a, "{\"type\":\"text\",\"text\":");
        try appendJsonEscaped(a, &jb, text);
        try jb.append(a, '}');
        n_blocks += 1;
    }
    for (tool_calls, 0..) |tc, ti| {
        if (n_blocks > 0) try jb.append(a, ',');
        var idb: [48]u8 = undefined;
        const tid = std.fmt.bufPrint(&idb, "toolu_{d}_{d}", .{ req_num, ti }) catch "toolu_0";
        try jb.appendSlice(a, "{\"type\":\"tool_use\",\"id\":\"");
        try jb.appendSlice(a, tid);
        try jb.appendSlice(a, "\",\"name\":");
        try appendJsonEscaped(a, &jb, tc.name);
        try jb.appendSlice(a, ",\"input\":");
        var valid_obj = false;
        if (std.json.parseFromSlice(std.json.Value, a, tc.arguments, .{})) |chk| {
            defer chk.deinit();
            if (chk.value == .object) valid_obj = true;
        } else |_| {}
        try jb.appendSlice(a, if (valid_obj) tc.arguments else "{}");
        try jb.append(a, '}');
        n_blocks += 1;
    }
    try jb.appendSlice(a, "],\"stop_reason\":\"");
    try jb.appendSlice(a, stop_reason);
    try jb.appendSlice(a, "\",\"stop_sequence\":");
    if (stop_seq) |ss| {
        try appendJsonEscaped(a, &jb, ss);
    } else {
        try jb.appendSlice(a, "null");
    }
    var ub: [256]u8 = undefined;
    const us = std.fmt.bufPrint(&ub, ",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"cache_read_input_tokens\":{d}}}}}", .{
        input_tokens, output_tokens, cached_tokens,
    }) catch ",\"usage\":{\"input_tokens\":0,\"output_tokens\":0}}";
    try jb.appendSlice(a, us);
    return jb.toOwnedSlice(a);
}

const AnthropicBlockKind = enum { none, thinking, text };

const AnthropicSseState = struct {
    block_idx: usize = 0,
    open_kind: AnthropicBlockKind = .none,

    fn appendMessageStart(a: std.mem.Allocator, b: *std.ArrayList(u8), msg_id: []const u8, model: []const u8, input_tokens: usize, cached_tokens: usize) !void {
        try b.appendSlice(a, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"");
        try b.appendSlice(a, msg_id);
        try b.appendSlice(a, "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
        try appendJsonEscaped(a, b, model);
        var ub: [256]u8 = undefined;
        const tail = std.fmt.bufPrint(&ub, ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0,\"cache_read_input_tokens\":{d}}}}}}}\n\n", .{
            input_tokens, cached_tokens,
        }) catch return error.FormatError;
        try b.appendSlice(a, tail);
    }

    fn sendMessageStart(a: std.mem.Allocator, sock: ws.SOCKET, msg_id: []const u8, model: []const u8, input_tokens: usize, cached_tokens: usize) bool {
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(a);
        appendMessageStart(a, &b, msg_id, model, input_tokens, cached_tokens) catch return false;
        return sendAll(sock, b.items);
    }

    fn appendCloseOpenBlock(self: *AnthropicSseState, a: std.mem.Allocator, b: *std.ArrayList(u8)) !void {
        if (self.open_kind == .none) return;
        var sb: [128]u8 = undefined;
        const s = std.fmt.bufPrint(&sb, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{self.block_idx - 1}) catch return error.FormatError;
        self.open_kind = .none;
        try b.appendSlice(a, s);
    }

    fn closeOpenBlock(self: *AnthropicSseState, a: std.mem.Allocator, sock: ws.SOCKET) bool {
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(a);
        self.appendCloseOpenBlock(a, &b) catch return false;
        if (b.items.len == 0) return true;
        return sendAll(sock, b.items);
    }

    fn appendText(self: *AnthropicSseState, a: std.mem.Allocator, b: *std.ArrayList(u8), is_thinking: bool, text: []const u8) !void {
        if (text.len == 0) return;
        const want: AnthropicBlockKind = if (is_thinking) .thinking else .text;
        if (self.open_kind != want) {
            try self.appendCloseOpenBlock(a, b);
            var sb: [256]u8 = undefined;
            const s = if (is_thinking)
                std.fmt.bufPrint(&sb, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n", .{self.block_idx}) catch return error.FormatError
            else
                std.fmt.bufPrint(&sb, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n", .{self.block_idx}) catch return error.FormatError;
            try b.appendSlice(a, s);
            self.block_idx += 1;
            self.open_kind = want;
        }
        var hdr: [160]u8 = undefined;
        const hs = if (is_thinking)
            std.fmt.bufPrint(&hdr, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":", .{self.block_idx - 1}) catch return error.FormatError
        else
            std.fmt.bufPrint(&hdr, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":", .{self.block_idx - 1}) catch return error.FormatError;
        try b.appendSlice(a, hs);
        try appendJsonEscaped(a, b, text);
        try b.appendSlice(a, "}}\n\n");
    }

    fn emitText(self: *AnthropicSseState, a: std.mem.Allocator, sock: ws.SOCKET, is_thinking: bool, text: []const u8) bool {
        if (text.len == 0) return true;
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(a);
        self.appendText(a, &b, is_thinking, text) catch return false;
        return sendAll(sock, b.items);
    }

    fn appendToolUse(self: *AnthropicSseState, a: std.mem.Allocator, b: *std.ArrayList(u8), req_num: u64, tc_idx: usize, tc: ParsedToolCall) !void {
        try self.appendCloseOpenBlock(a, b);
        const idx = self.block_idx;
        self.block_idx += 1;
        var hdr: [160]u8 = undefined;
        const h1 = std.fmt.bufPrint(&hdr, "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_{d}_{d}\",\"name\":", .{ idx, req_num, tc_idx }) catch return error.FormatError;
        try b.appendSlice(a, h1);
        try appendJsonEscaped(a, b, tc.name);
        try b.appendSlice(a, ",\"input\":{}}}\n\n");
        const h2 = std.fmt.bufPrint(&hdr, "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":", .{idx}) catch return error.FormatError;
        try b.appendSlice(a, h2);
        try appendJsonEscaped(a, b, tc.arguments);
        try b.appendSlice(a, "}}\n\n");
        const h3 = std.fmt.bufPrint(&hdr, "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{idx}) catch return error.FormatError;
        try b.appendSlice(a, h3);
    }

    fn emitToolUse(self: *AnthropicSseState, a: std.mem.Allocator, sock: ws.SOCKET, req_num: u64, tc_idx: usize, tc: ParsedToolCall) bool {
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(a);
        self.appendToolUse(a, &b, req_num, tc_idx, tc) catch return false;
        return sendAll(sock, b.items);
    }

    fn appendMessageEnd(self: *AnthropicSseState, a: std.mem.Allocator, b: *std.ArrayList(u8), stop_reason: []const u8, stop_seq: ?[]const u8, output_tokens: usize) !void {
        try self.appendCloseOpenBlock(a, b);
        try b.appendSlice(a, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"");
        try b.appendSlice(a, stop_reason);
        try b.appendSlice(a, "\",\"stop_sequence\":");
        if (stop_seq) |ss| {
            try appendJsonEscaped(a, b, ss);
        } else {
            try b.appendSlice(a, "null");
        }
        var ub: [128]u8 = undefined;
        const tail = std.fmt.bufPrint(&ub, "}},\"usage\":{{\"output_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n", .{output_tokens}) catch return error.FormatError;
        try b.appendSlice(a, tail);
    }

    fn sendMessageEnd(self: *AnthropicSseState, a: std.mem.Allocator, sock: ws.SOCKET, stop_reason: []const u8, stop_seq: ?[]const u8, output_tokens: usize) bool {
        var b: std.ArrayList(u8) = .empty;
        defer b.deinit(a);
        self.appendMessageEnd(a, &b, stop_reason, stop_seq, output_tokens) catch return false;
        return sendAll(sock, b.items);
    }
};

test "partialMatchTailLen holds 0 bytes on prose and exact prefix on partial stops" {
    const stops = [_][]const u8{ ", 6", "\n```" };
    try std.testing.expectEqual(@as(usize, 0), partialMatchTailLen("1, 2, 3, 4, 5", &stops));
    try std.testing.expectEqual(@as(usize, 1), partialMatchTailLen("1, 2, 3, 4, 5,", &stops));
    try std.testing.expectEqual(@as(usize, 2), partialMatchTailLen("1, 2, 3, 4, 5, ", &stops));
    try std.testing.expectEqual(@as(usize, 3), partialMatchTailLen("code\n``", &stops));
}

test "parseToolCalls handles parameters alias and bare JSON tool call fallback" {
    const a = std.testing.allocator;
    var p1 = try parseToolCalls(a, "<tool_call>{\"name\":\"read_file\",\"parameters\":{\"path\":\"a.zig\"}}</tool_call>");
    defer p1.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), p1.tool_calls.len);
    try std.testing.expectEqualStrings("read_file", p1.tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"path\":\"a.zig\"}", p1.tool_calls[0].arguments);

    var p2 = try parseToolCalls(a, "{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Helsinki\"}}");
    defer p2.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), p2.tool_calls.len);
    try std.testing.expectEqualStrings("get_weather", p2.tool_calls[0].name);
    try std.testing.expectEqualStrings("", p2.clean_text);
}

test "parseAnthropicRequest and buildAnthropicMessageJson round-trip Claude Code payloads" {
    const a = std.testing.allocator;
    const body =
        \\{
        \\  "model": "qwen4-35b-a3b",
        \\  "max_tokens": 256,
        \\  "system": [{"type": "text", "text": "Be concise."}],
        \\  "thinking": {"type": "enabled", "budget_tokens": 128},
        \\  "stop_sequences": ["DONE"],
        \\  "tools": [{"name": "get_weather", "description": "Fetch weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        \\  "messages": [
        \\    {"role": "user", "content": [{"type": "text", "text": "Weather in Helsinki?"}]},
        \\    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Helsinki"}}]},
        \\    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "4C clear"}]}]}
        \\  ]
        \\}
    ;
    var req = try parseAnthropicRequest(a, body, false);
    defer req.deinit(a);
    try std.testing.expectEqual(@as(usize, 256), req.max_tokens);
    try std.testing.expectEqual(@as(?bool, true), req.enable_thinking);
    try std.testing.expect(req.has_tools);
    try std.testing.expectEqual(@as(usize, 1), req.stop_seqs.len);
    try std.testing.expectEqualStrings("DONE", req.stop_seqs[0]);
    try std.testing.expectEqual(@as(usize, 4), req.messages.len);
    try std.testing.expectEqualStrings("system", req.messages[0].role);
    try std.testing.expect(std.mem.indexOf(u8, req.messages[0].content, "get_weather") != null);
    try std.testing.expectEqualStrings("tool", req.messages[3].role);
    try std.testing.expectEqualStrings("4C clear", req.messages[3].content);

    const tcs = [_]ParsedToolCall{.{ .name = @constCast("get_weather"), .arguments = @constCast("{\"city\":\"Helsinki\"}") }};
    const resp_json = try buildAnthropicMessageJson(a, "msg_1", "qwen4-35b-a3b", "Checking weather.", "", &tcs, 1, "tool_use", null, 100, 80, 20);
    defer a.free(resp_json);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, resp_json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try std.testing.expectEqualStrings("tool_use", root.get("stop_reason").?.string);
    try std.testing.expectEqual(@as(i64, 80), root.get("usage").?.object.get("cache_read_input_tokens").?.integer);
    try std.testing.expectEqual(@as(usize, 2), root.get("content").?.array.items.len);
    try std.testing.expectEqualStrings("Helsinki", root.get("content").?.array.items[1].object.get("input").?.object.get("city").?.string);

    // Verify EVERY emitted Anthropic SSE event data line is strict, parseable JSON!
    var sse_buf: std.ArrayList(u8) = .empty;
    defer sse_buf.deinit(a);
    var sse = AnthropicSseState{};
    try AnthropicSseState.appendMessageStart(a, &sse_buf, "msg_1", "qwen4-35b-a3b", 100, 80);
    try sse.appendText(a, &sse_buf, true, "thinking step");
    try sse.appendText(a, &sse_buf, false, "visible reply");
    try sse.appendToolUse(a, &sse_buf, 1, 0, tcs[0]);
    try sse.appendMessageEnd(a, &sse_buf, "tool_use", null, 20);
    var data_lines: usize = 0;
    var lines = std.mem.splitScalar(u8, sse_buf.items, '\n');
    while (lines.next()) |ln| {
        if (std.mem.startsWith(u8, ln, "data: ")) {
            const p = try std.json.parseFromSlice(std.json.Value, a, ln["data: ".len..], .{});
            defer p.deinit();
            try std.testing.expect(p.value == .object);
            data_lines += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 12), data_lines);
}

fn sendAll(sock: ws.SOCKET, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const chunk: i32 = @intCast(@min(data.len - off, 65536));
        const n = sockSend(sock, data.ptr + off, chunk, 0);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn sendHttpJson(a: std.mem.Allocator, sock: ws.SOCKET, status: []const u8, json_body: []const u8) void {
    var hdr: [512]u8 = undefined;
    const hs = std.fmt.bufPrint(&hdr, "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n", .{
        status, json_body.len,
    }) catch return;
    _ = a;
    if (!sendAll(sock, hs)) return;
    _ = sendAll(sock, json_body);
}

/// Honest per-process telemetry (P0a). `spec_decode_active` is true only when
/// the last completed request offered at least one draft. Uninstrumented
/// totals stay 0 instead of being guessed.
const SpecStats = struct {
    requests_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    prefill_tokens_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    decode_tokens_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    rounds: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    offered: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    accepted: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    verify_rows: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    draft_us_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    verify_us_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    commit_us_total: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    parks: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    probes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    last_spec_active: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
};
var g_spec_stats: SpecStats = .{};

fn recordSpecStats(prompt_tokens: usize, decode_tokens: usize, rounds: usize, offered: usize, accepted: usize, verify_rows: usize, draft_us: u64, verify_us: u64, commit_us: u64, spec_active: bool) void {
    const s = &g_spec_stats;
    _ = s.requests_total.fetchAdd(1, .monotonic);
    _ = s.prefill_tokens_total.fetchAdd(@intCast(prompt_tokens), .monotonic);
    _ = s.decode_tokens_total.fetchAdd(@intCast(decode_tokens), .monotonic);
    _ = s.rounds.fetchAdd(@intCast(rounds), .monotonic);
    _ = s.offered.fetchAdd(@intCast(offered), .monotonic);
    _ = s.accepted.fetchAdd(@intCast(accepted), .monotonic);
    _ = s.verify_rows.fetchAdd(@intCast(verify_rows), .monotonic);
    _ = s.draft_us_total.fetchAdd(draft_us, .monotonic);
    _ = s.verify_us_total.fetchAdd(verify_us, .monotonic);
    _ = s.commit_us_total.fetchAdd(commit_us, .monotonic);
    s.last_spec_active.store(spec_active, .release);
}

fn statsJson(a: std.mem.Allocator) ![]u8 {
    const s = &g_spec_stats;
    const active: u8 = if (s.last_spec_active.load(.acquire)) 1 else 0;
    return std.fmt.allocPrint(a,
        "{{\"oecp_version\":\"1.0\",\"mode\":\"native\",\"spec_decode_active\":{s},\"requests_total\":{d},\"prefill_tokens_total\":{d},\"decode_tokens_total\":{d},\"spec\":{{\"rounds\":{d},\"offered\":{d},\"accepted\":{d},\"verify_rows\":{d},\"draft_us_total\":{d},\"verify_us_total\":{d},\"commit_us_total\":{d},\"parks\":{d},\"probes\":{d}}},\"cache\":{{\"prefix_hits\":0,\"prefix_tokens_reused\":0,\"state_exports\":0,\"state_imports\":0}}}}",
        .{
            if (active == 1) "true" else "false",
            s.requests_total.load(.acquire),
            s.prefill_tokens_total.load(.acquire),
            s.decode_tokens_total.load(.acquire),
            s.rounds.load(.acquire),
            s.offered.load(.acquire),
            s.accepted.load(.acquire),
            s.verify_rows.load(.acquire),
            s.draft_us_total.load(.acquire),
            s.verify_us_total.load(.acquire),
            s.commit_us_total.load(.acquire),
            s.parks.load(.acquire),
            s.probes.load(.acquire),
        },
    );
}

fn sendStatsJson(a: std.mem.Allocator, sock: ws.SOCKET) void {
    if (statsJson(a)) |js| {
        defer a.free(js);
        sendHttpJson(a, sock, "200 OK", js);
    } else |_| {
        sendHttpJson(a, sock, "500 Internal Server Error", "{\"error\":{\"message\":\"stats unavailable\"}}");
    }
}

fn appendTokenIdsJson(a: std.mem.Allocator, out: *std.ArrayList(u8), ids: []const u32) !void {
    try out.appendSlice(a, "\"token_ids\":[");
    for (ids, 0..) |id, i| {
        if (i > 0) try out.append(a, ',');
        var b: [16]u8 = undefined;
        const s = std.fmt.bufPrint(&b, "{d}", .{id}) catch unreachable;
        try out.appendSlice(a, s);
    }
    try out.append(a, ']');
}

fn findHeaderEnd(buf: []const u8) ?usize {
    return std.mem.indexOf(u8, buf, "\r\n\r\n");
}

pub fn parseContentLengthStrict(headers: []const u8) !?usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            if (val.len == 0) return error.InvalidContentLength;
            return std.fmt.parseInt(usize, val, 10) catch return error.InvalidContentLength;
        }
    }
    return null;
}

fn parseContentLength(headers: []const u8) ?usize {
    return parseContentLengthStrict(headers) catch null;
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn isChunkedEncoding(headers: []const u8) bool {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 18 and std.ascii.eqlIgnoreCase(line[0..18], "transfer-encoding:")) {
            if (containsIgnoreCase(line[18..], "chunked")) return true;
        }
    }
    return false;
}

fn isChunkedBodyComplete(body: []const u8) bool {
    var pos: usize = 0;
    while (true) {
        const crlf = std.mem.indexOfPos(u8, body, pos, "\r\n") orelse return false;
        const line = body[pos..crlf];
        const semi = std.mem.indexOfScalar(u8, line, ';') orelse line.len;
        const size_str = std.mem.trim(u8, line[0..semi], " \t");
        if (size_str.len == 0) return true;
        const chunk_len = std.fmt.parseInt(usize, size_str, 16) catch return true;
        pos = crlf + 2;
        if (chunk_len == 0) {
            if (pos + 2 > body.len) return false;
            if (std.mem.startsWith(u8, body[pos..], "\r\n")) return true;
            return std.mem.indexOfPos(u8, body, pos, "\r\n\r\n") != null;
        }
        if (chunk_len > body.len - pos or pos + chunk_len + 2 > body.len) return false;
        if (!std.mem.eql(u8, body[pos + chunk_len .. pos + chunk_len + 2], "\r\n")) return true;
        pos += chunk_len + 2;
    }
}

pub fn decodeChunked(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var pos: usize = 0;
    var saw_zero = false;
    while (pos < raw.len) {
        const crlf = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse return error.InvalidChunkedBody;
        const line = raw[pos..crlf];
        const semi = std.mem.indexOfScalar(u8, line, ';') orelse line.len;
        const size_str = std.mem.trim(u8, line[0..semi], " \t");
        if (size_str.len == 0) return error.InvalidChunkedBody;
        const chunk_len = std.fmt.parseInt(usize, size_str, 16) catch return error.InvalidChunkedBody;
        pos = crlf + 2;
        if (chunk_len == 0) {
            if (pos + 2 > raw.len) return error.InvalidChunkedBody;
            if (!std.mem.startsWith(u8, raw[pos..], "\r\n") and std.mem.indexOfPos(u8, raw, pos, "\r\n\r\n") == null) {
                return error.InvalidChunkedBody;
            }
            saw_zero = true;
            break;
        }
        if (chunk_len > raw.len - pos or pos + chunk_len + 2 > raw.len) return error.InvalidChunkedBody;
        if (!std.mem.eql(u8, raw[pos + chunk_len .. pos + chunk_len + 2], "\r\n")) return error.InvalidChunkedBody;
        try out.appendSlice(a, raw[pos .. pos + chunk_len]);
        pos += chunk_len + 2;
    }
    if (!saw_zero) return error.InvalidChunkedBody;
    return out.toOwnedSlice(a);
}

const HttpRequest = struct {
    raw: []u8,
    hdr_end: usize,
    method: []const u8,
    path: []const u8,
    body: []u8,
    chunked: bool,

    fn deinit(self: *HttpRequest, a: std.mem.Allocator) void {
        a.free(self.body);
        a.free(self.raw);
    }
};

fn readHttpRequest(a: std.mem.Allocator, client: WinSocket) ?HttpRequest {
    var raw_req: std.ArrayList(u8) = .empty;
    defer raw_req.deinit(a);
    var rx_chunk: [16384]u8 = undefined;
    var hdr_end_opt: ?usize = null;
    var expected_total: ?usize = null;
    var chunked = false;
    var too_large = false;
    var bad_cl = false;
    var alloc_failed = false;

    while (true) {
        if (hdr_end_opt) |he| {
            if (expected_total) |et| {
                if (raw_req.items.len >= et) break;
            } else if (chunked) {
                const body_slice = if (raw_req.items.len > he + 4) raw_req.items[he + 4 ..] else "";
                if (isChunkedBodyComplete(body_slice)) break;
                if (raw_req.items.len - (he + 4) > MAX_HTTP_BODY_BYTES) {
                    too_large = true;
                    break;
                }
            } else break;
        } else if (raw_req.items.len > 64 * 1024) {
            too_large = true;
            break;
        }

        const n = sockRecv(client, &rx_chunk, rx_chunk.len, 0);
        if (n <= 0) break;
        raw_req.appendSlice(a, rx_chunk[0..@intCast(n)]) catch {
            alloc_failed = true;
            break;
        };
        if (hdr_end_opt == null) {
            if (findHeaderEnd(raw_req.items)) |he| {
                hdr_end_opt = he;
                const hdrs = raw_req.items[0..he];
                const cl_opt = parseContentLengthStrict(hdrs) catch {
                    bad_cl = true;
                    break;
                };
                if (cl_opt) |cl| {
                    if (cl > MAX_HTTP_BODY_BYTES) {
                        too_large = true;
                        break;
                    }
                    expected_total = he + 4 + cl;
                } else if (isChunkedEncoding(hdrs)) {
                    chunked = true;
                } else break;
            }
        }
    }

    if (alloc_failed) {
        sendHttpJson(a, client, "503 Service Unavailable", "{\"error\":{\"message\":\"Out of memory\",\"type\":\"service_unavailable\"}}");
        return null;
    }
    if (bad_cl) {
        sendHttpJson(a, client, "400 Bad Request", "{\"error\":{\"message\":\"Invalid Content-Length header\",\"type\":\"invalid_request_error\"}}");
        return null;
    }
    if (too_large) {
        sendHttpJson(a, client, "413 Payload Too Large", "{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}");
        return null;
    }
    const hdr_end = hdr_end_opt orelse return null;
    if (expected_total) |et| {
        if (raw_req.items.len < et) {
            sendHttpJson(a, client, "400 Bad Request", "{\"error\":{\"message\":\"Truncated request body\",\"type\":\"invalid_request_error\"}}");
            return null;
        }
    }

    const raw_body = if (expected_total) |et|
        raw_req.items[hdr_end + 4 .. et]
    else if (raw_req.items.len > hdr_end + 4)
        raw_req.items[hdr_end + 4 ..]
    else
        "";
    const decoded_body = if (chunked)
        (decodeChunked(a, raw_body) catch {
            sendHttpJson(a, client, "400 Bad Request", "{\"error\":{\"message\":\"Invalid chunked encoding\",\"type\":\"invalid_request_error\"}}");
            return null;
        })
    else
        (a.dupe(u8, raw_body) catch {
            sendHttpJson(a, client, "503 Service Unavailable", "{\"error\":{\"message\":\"Out of memory\",\"type\":\"service_unavailable\"}}");
            return null;
        });
    errdefer a.free(decoded_body);
    if (decoded_body.len > MAX_HTTP_BODY_BYTES) {
        a.free(decoded_body);
        sendHttpJson(a, client, "413 Payload Too Large", "{\"error\":{\"message\":\"Request body exceeds 16 MiB limit\",\"type\":\"invalid_request_error\"}}");
        return null;
    }

    const owned_raw = raw_req.toOwnedSlice(a) catch {
        a.free(decoded_body);
        sendHttpJson(a, client, "503 Service Unavailable", "{\"error\":{\"message\":\"Out of memory\",\"type\":\"service_unavailable\"}}");
        return null;
    };
    const hdr_block = owned_raw[0..hdr_end];
    const first_crlf = std.mem.indexOf(u8, hdr_block, "\r\n") orelse hdr_block.len;
    var parts = std.mem.splitScalar(u8, hdr_block[0..first_crlf], ' ');
    const method = parts.next() orelse {
        a.free(owned_raw);
        a.free(decoded_body);
        return null;
    };
    const full_path = parts.next() orelse {
        a.free(owned_raw);
        a.free(decoded_body);
        return null;
    };
    const q_idx = std.mem.indexOfScalar(u8, full_path, '?') orelse full_path.len;
    const path = full_path[0..q_idx];

    return .{
        .raw = owned_raw,
        .hdr_end = hdr_end,
        .method = method,
        .path = path,
        .body = decoded_body,
        .chunked = chunked,
    };
}

pub fn parseReloadHeadPath(a: std.mem.Allocator, body: []const u8, fallback_path: ?[*:0]const u8) ![:0]u8 {
    const trimmed = std.mem.trim(u8, body, " \t\r\n");
    if (trimmed.len == 0) {
        const fp = fallback_path orelse return error.MissingHeadPath;
        const span = std.mem.span(fp);
        if (span.len == 0) return error.MissingHeadPath;
        return try a.dupeSentinel(u8, span, 0);
    }
    var parsed = std.json.parseFromSlice(std.json.Value, a, trimmed, .{}) catch return error.InvalidJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRequest;
    if (parsed.value.object.get("path")) |pv| {
        if (pv != .string or pv.string.len == 0) return error.MissingHeadPath;
        return try a.dupeSentinel(u8, pv.string, 0);
    }
    const fp = fallback_path orelse return error.MissingHeadPath;
    const span = std.mem.span(fp);
    if (span.len == 0) return error.MissingHeadPath;
    return try a.dupeSentinel(u8, span, 0);
}

fn parseIpv4(host: []const u8) [4]u8 {
    if (std.mem.eql(u8, host, "0.0.0.0") or std.mem.eql(u8, host, "*")) return .{ 0, 0, 0, 0 };
    var out: [4]u8 = .{ 127, 0, 0, 1 };
    var it = std.mem.splitScalar(u8, host, '.');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i >= 4) return .{ 127, 0, 0, 1 };
        out[i] = std.fmt.parseInt(u8, part, 10) catch return .{ 127, 0, 0, 1 };
    }
    return if (i == 4) out else .{ 127, 0, 0, 1 };
}

fn sendSseField(a: std.mem.Allocator, sock: ws.SOCKET, req_id: []const u8, model: []const u8, field: []const u8, content: []const u8) bool {
    if (content.len == 0) return true;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    buf.appendSlice(a, "data: {\"id\":\"") catch return false;
    buf.appendSlice(a, req_id) catch return false;
    buf.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"created\":1733300000,\"model\":") catch return false;
    appendJsonEscaped(a, &buf, model) catch return false;
    buf.appendSlice(a, ",\"choices\":[{\"index\":0,\"delta\":{\"") catch return false;
    buf.appendSlice(a, field) catch return false;
    buf.appendSlice(a, "\":") catch return false;
    appendJsonEscaped(a, &buf, content) catch return false;
    buf.appendSlice(a, "},\"finish_reason\":null}]}\n\n") catch return false;
    return sendAll(sock, buf.items);
}

fn sendSseToolHeader(a: std.mem.Allocator, sock: ws.SOCKET, req_id: []const u8, model: []const u8, req_num: u64, tc_idx: usize, fn_name: []const u8, init_args: []const u8) bool {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    buf.appendSlice(a, "data: {\"id\":\"") catch return false;
    buf.appendSlice(a, req_id) catch return false;
    buf.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"created\":1733300000,\"model\":") catch return false;
    appendJsonEscaped(a, &buf, model) catch return false;
    var idb: [256]u8 = undefined;
    const hdr = std.fmt.bufPrint(&idb, ",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_{d}_{d}\",\"type\":\"function\",\"function\":{{\"name\":", .{ tc_idx, req_num, tc_idx }) catch return false;
    buf.appendSlice(a, hdr) catch return false;
    appendJsonEscaped(a, &buf, fn_name) catch return false;
    buf.appendSlice(a, ",\"arguments\":") catch return false;
    appendJsonEscaped(a, &buf, init_args) catch return false;
    buf.appendSlice(a, "}}]},\"finish_reason\":null}]}\n\n") catch return false;
    return sendAll(sock, buf.items);
}

fn sendSseToolArgDelta(a: std.mem.Allocator, sock: ws.SOCKET, req_id: []const u8, model: []const u8, tc_idx: usize, arg_frag: []const u8) bool {
    if (arg_frag.len == 0) return true;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    buf.appendSlice(a, "data: {\"id\":\"") catch return false;
    buf.appendSlice(a, req_id) catch return false;
    buf.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"created\":1733300000,\"model\":") catch return false;
    appendJsonEscaped(a, &buf, model) catch return false;
    var idb: [256]u8 = undefined;
    const hdr = std.fmt.bufPrint(&idb, ",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"function\":{{\"arguments\":", .{tc_idx}) catch return false;
    buf.appendSlice(a, hdr) catch return false;
    appendJsonEscaped(a, &buf, arg_frag) catch return false;
    buf.appendSlice(a, "}}]},\"finish_reason\":null}]}\n\n") catch return false;
    return sendAll(sock, buf.items);
}

/// Append JSON-escaped inner body (WITHOUT surrounding quotes) so streaming parameter chunks form valid JSON strings.
fn appendJsonInnerEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x08 => try out.appendSlice(a, "\\b"),
            0x0C => try out.appendSlice(a, "\\f"),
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
}

/// Split optional leading `<think>...</think>` (or implicit-open `...</think>`) block from `raw`
/// for non-streaming `reasoning_content` + `content`.
pub fn splitThinking(raw: []const u8) struct { reasoning: []const u8, rest: []const u8 } {
    const t_open = "<think>";
    const t_close = "</think>";
    if (std.mem.indexOf(u8, raw, t_close)) |e| {
        const body_start = if (std.mem.indexOf(u8, raw[0..e], t_open)) |s| s + t_open.len else 0;
        return .{
            .reasoning = std.mem.trim(u8, raw[body_start..e], " \t\r\n"),
            .rest = std.mem.trimStart(u8, raw[e + t_close.len ..], " \t\r\n"),
        };
    }
    return .{ .reasoning = "", .rest = raw };
}

/// Return the byte length of the longest prefix of `bytes` that ends on a complete UTF-8 codepoint.
/// Any 1..3 trailing bytes that start an incomplete multi-byte UTF-8 sequence are held back for the next token.
pub fn completeUtf8PrefixLen(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    const max_back: usize = @min(bytes.len, 3);
    var k: usize = 1;
    while (k <= max_back) : (k += 1) {
        const b = bytes[bytes.len - k];
        if ((b & 0x80) == 0) return bytes.len; // ASCII byte -> complete
        if ((b & 0xC0) == 0xC0) {
            // Leading byte of a multi-byte UTF-8 sequence
            const expected: usize = if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
            if (k < expected) return bytes.len - k;
            return bytes.len;
        }
    }
    return bytes.len;
}

fn qpcNow() i64 {
    if (comptime hrx.is_supported) {
        var t: i64 = 0;
        _ = hrx.win.QueryPerformanceCounter(&t);
        return t;
    }
    return 0;
}

const StreamPhase = enum { normal, thinking, tool_wait_fn, tool_in_fn, tool_in_param, tool_json_buf };

const StreamCbCtx = struct {
    a: std.mem.Allocator,
    sock: ws.SOCKET,
    req_id: []const u8,
    req_num: u64,
    model: []const u8,
    stream: bool,
    has_tools: bool,
    think_as_content: bool = false,
    live_log: bool = false,
    freq: i64 = 1,
    req_t0: i64 = 0,
    first_tok_t: i64 = 0,
    last_log_t: i64 = 0,
    tok_count: usize = 0,
    capture_ids: bool = false,
    token_ids: std.ArrayList(u32) = .empty,
    stop_seqs: [][]u8,
    stop_guard: usize = 0,
    matched_stop_seq: ?[]const u8 = null,
    is_anthropic: bool = false,
    anth_sse: AnthropicSseState = .{},
    accum: std.ArrayList(u8),
    utf8_pending: [4]u8 = @splat(0),
    utf8_len: usize = 0,
    tag_buf: std.ArrayList(u8) = .empty,
    phase: StreamPhase = .normal,
    tc_idx: usize = 0,
    tc_param_cnt: usize = 0,
    tc_val_started: bool = false,
    tc_val_is_str: bool = false,
    streamed_tc_count: usize = 0,
    disconnected: bool = false,

    fn phaseLabel(self: *const StreamCbCtx) []const u8 {
        return switch (self.phase) {
            .normal => "text",
            .thinking => "thinking",
            .tool_wait_fn, .tool_in_fn, .tool_in_param, .tool_json_buf => "tool",
        };
    }

    fn thinkField(self: *const StreamCbCtx) []const u8 {
        return if (self.think_as_content) "content" else "reasoning_content";
    }

    fn sendFieldDelta(self: *StreamCbCtx, field: []const u8, text: []const u8) bool {
        if (text.len == 0) return true;
        if (self.is_anthropic) {
            const is_th = std.mem.eql(u8, field, "reasoning_content");
            return self.anth_sse.emitText(self.a, self.sock, is_th, text);
        }
        return sendSseField(self.a, self.sock, self.req_id, self.model, field, text);
    }

    fn deinit(self: *StreamCbCtx) void {
        self.accum.deinit(self.a);
        self.tag_buf.deinit(self.a);
        if (self.capture_ids) self.token_ids.deinit(self.a);
    }

    fn consumeFront(self: *StreamCbCtx, n: usize) void {
        if (n >= self.tag_buf.items.len) {
            self.tag_buf.clearRetainingCapacity();
            return;
        }
        const rem = self.tag_buf.items.len - n;
        std.mem.copyForwards(u8, self.tag_buf.items[0..rem], self.tag_buf.items[n..]);
        self.tag_buf.items.len = rem;
    }

    fn emitArgFrag(self: *StreamCbCtx, frag: []const u8) bool {
        if (!sendSseToolArgDelta(self.a, self.sock, self.req_id, self.model, self.tc_idx, frag)) {
            self.disconnected = true;
            return false;
        }
        return true;
    }

    fn emitEscapedParamBody(self: *StreamCbCtx, raw: []const u8) bool {
        if (raw.len == 0) return true;
        var esc: std.ArrayList(u8) = .empty;
        defer esc.deinit(self.a);
        appendJsonInnerEscaped(self.a, &esc, raw) catch return false;
        return self.emitArgFrag(esc.items);
    }

    fn processTagBuf(self: *StreamCbCtx, is_eof: bool) bool {
        while (self.tag_buf.items.len > 0) {
            const buf = self.tag_buf.items;
            switch (self.phase) {
                .normal => {
                    const idx_think = std.mem.indexOf(u8, buf, "<think>");
                    const idx_tc = if (self.has_tools) std.mem.indexOf(u8, buf, "<tool_call>") else null;
                    var hit_pos: ?usize = null;
                    var hit_is_think = false;
                    if (idx_think) |ti| {
                        hit_pos = ti;
                        hit_is_think = true;
                    }
                    if (idx_tc) |ci| {
                        if (hit_pos == null or ci < hit_pos.?) {
                            hit_pos = ci;
                            hit_is_think = false;
                        }
                    }
                    if (hit_pos) |hp| {
                        if (hp > 0) {
                            if (!self.sendFieldDelta("content", buf[0..hp])) {
                                self.disconnected = true;
                                return false;
                            }
                        }
                        if (hit_is_think) {
                            self.consumeFront(hp + "<think>".len);
                            self.phase = .thinking;
                            if (self.think_as_content and !self.is_anthropic) {
                                if (!self.sendFieldDelta("content", "💭 ")) {
                                    self.disconnected = true;
                                    return false;
                                }
                            }
                        } else {
                            self.consumeFront(hp + "<tool_call>".len);
                            self.phase = if (self.is_anthropic) .tool_json_buf else .tool_wait_fn;
                            self.tc_param_cnt = 0;
                        }
                        continue;
                    }
                    if (is_eof) {
                        if (!self.sendFieldDelta("content", buf)) {
                            self.disconnected = true;
                            return false;
                        }
                        self.tag_buf.clearRetainingCapacity();
                        break;
                    }
                    const tag_keep = if (std.mem.lastIndexOfScalar(u8, buf, '<')) |lt|
                        (if (buf.len - lt < 12) lt else buf.len)
                    else
                        buf.len;
                    const stop_hold = partialMatchTailLen(buf, self.stop_seqs);
                    const stop_cap = buf.len - stop_hold;
                    const keep_from = completeUtf8PrefixLen(buf[0..@min(tag_keep, stop_cap)]);
                    if (keep_from > 0) {
                        if (!self.sendFieldDelta("content", buf[0..keep_from])) {
                            self.disconnected = true;
                            return false;
                        }
                        self.consumeFront(keep_from);
                    }
                    break;
                },
                .thinking => {
                    const tf = self.thinkField();
                    if (std.mem.indexOf(u8, buf, "</think>")) |ep| {
                        if (ep > 0) {
                            if (!self.sendFieldDelta(tf, buf[0..ep])) {
                                self.disconnected = true;
                                return false;
                            }
                        }
                        if (self.think_as_content and !self.is_anthropic) {
                            if (!self.sendFieldDelta("content", "\n\n")) {
                                self.disconnected = true;
                                return false;
                            }
                        }
                        var skip = ep + "</think>".len;
                        while (skip < buf.len and (buf[skip] == '\n' or buf[skip] == '\r')) : (skip += 1) {}
                        self.consumeFront(skip);
                        self.phase = .normal;
                        continue;
                    }
                    if (is_eof) {
                        if (!self.sendFieldDelta(tf, buf)) {
                            self.disconnected = true;
                            return false;
                        }
                        self.tag_buf.clearRetainingCapacity();
                        break;
                    }
                    const keep_from = if (std.mem.lastIndexOfScalar(u8, buf, '<')) |lt|
                        (if (buf.len - lt < 9) lt else buf.len)
                    else
                        buf.len;
                    if (keep_from > 0) {
                        if (!self.sendFieldDelta(tf, buf[0..keep_from])) {
                            self.disconnected = true;
                            return false;
                        }
                        self.consumeFront(keep_from);
                    }
                    break;
                },
                .tool_wait_fn => {
                    var ws_n: usize = 0;
                    while (ws_n < buf.len and (buf[ws_n] == ' ' or buf[ws_n] == '\t' or buf[ws_n] == '\r' or buf[ws_n] == '\n')) : (ws_n += 1) {}
                    if (ws_n > 0) {
                        self.consumeFront(ws_n);
                        continue;
                    }
                    if (buf[0] == '{') {
                        self.phase = .tool_json_buf;
                        break;
                    }
                    if (std.mem.startsWith(u8, buf, "<function=")) {
                        if (std.mem.indexOfScalarPos(u8, buf, "<function=".len, '>')) |gt| {
                            const fn_name = std.mem.trim(u8, buf["<function=".len..gt], " \t\r\n");
                            if (self.think_as_content) {
                                var tb: [128]u8 = undefined;
                                const note = std.fmt.bufPrint(&tb, "\n⚙ {s}...\n", .{fn_name}) catch "\n⚙ tool...\n";
                                if (!sendSseField(self.a, self.sock, self.req_id, self.model, "content", note)) {
                                    self.disconnected = true;
                                    return false;
                                }
                            }
                            if (!sendSseToolHeader(self.a, self.sock, self.req_id, self.model, self.req_num, self.tc_idx, fn_name, "{")) {
                                self.disconnected = true;
                                return false;
                            }
                            self.streamed_tc_count += 1;
                            self.consumeFront(gt + 1);
                            self.phase = .tool_in_fn;
                            continue;
                        }
                        break;
                    }
                    if (buf.len >= 10) {
                        self.phase = .tool_json_buf;
                        break;
                    }
                    break;
                },
                .tool_in_fn => {
                    if (std.mem.indexOf(u8, buf, "<parameter=")) |ps| {
                        if (std.mem.indexOfScalarPos(u8, buf, ps + "<parameter=".len, '>')) |gt| {
                            const key = std.mem.trim(u8, buf[ps + "<parameter=".len .. gt], " \t\r\n");
                            var khdr: std.ArrayList(u8) = .empty;
                            defer khdr.deinit(self.a);
                            if (self.tc_param_cnt > 0) khdr.append(self.a, ',') catch return false;
                            appendJsonEscaped(self.a, &khdr, key) catch return false;
                            khdr.append(self.a, ':') catch return false;
                            if (!self.emitArgFrag(khdr.items)) return false;
                            self.tc_param_cnt += 1;
                            self.tc_val_started = false;
                            self.tc_val_is_str = false;
                            self.consumeFront(gt + 1);
                            self.phase = .tool_in_param;
                            continue;
                        }
                        break;
                    }
                    if (std.mem.indexOf(u8, buf, "</function>")) |fe| {
                        if (!self.emitArgFrag("}")) return false;
                        self.tc_idx += 1;
                        self.consumeFront(fe + "</function>".len);
                        if (std.mem.indexOf(u8, self.tag_buf.items, "</tool_call>")) |te| {
                            self.consumeFront(te + "</tool_call>".len);
                        }
                        self.phase = .normal;
                        continue;
                    }
                    if (std.mem.indexOf(u8, buf, "</tool_call>")) |te| {
                        if (!self.emitArgFrag("}")) return false;
                        self.tc_idx += 1;
                        self.consumeFront(te + "</tool_call>".len);
                        self.phase = .normal;
                        continue;
                    }
                    if (is_eof) {
                        _ = self.emitArgFrag("}");
                        self.tc_idx += 1;
                        self.tag_buf.clearRetainingCapacity();
                    }
                    break;
                },
                .tool_in_param => {
                    if (!self.tc_val_started) {
                        if (buf[0] == '\n') {
                            self.consumeFront(1);
                            self.tc_val_started = true;
                            continue;
                        } else if (buf.len >= 2 and buf[0] == '\r' and buf[1] == '\n') {
                            self.consumeFront(2);
                            self.tc_val_started = true;
                            continue;
                        } else if (buf[0] == '\r' and !is_eof) {
                            break;
                        }
                        self.tc_val_started = true;
                    }
                    if (std.mem.indexOf(u8, buf, "</parameter>")) |pe| {
                        var val = buf[0..pe];
                        if (std.mem.endsWith(u8, val, "\r\n")) val = val[0 .. val.len - 2] else if (std.mem.endsWith(u8, val, "\n")) val = val[0 .. val.len - 1];
                        if (!self.tc_val_is_str) {
                            const tv = std.mem.trim(u8, val, " \t\r\n");
                            const is_lit = (tv.len > 0 and (tv[0] == '{' or tv[0] == '[' or
                                std.mem.eql(u8, tv, "true") or std.mem.eql(u8, tv, "false") or std.mem.eql(u8, tv, "null")));
                            var ok_lit = false;
                            if (is_lit) {
                                if (std.json.parseFromSlice(std.json.Value, self.a, tv, .{})) |chk| {
                                    chk.deinit();
                                    ok_lit = true;
                                } else |_| {}
                            }
                            if (ok_lit) {
                                if (!self.emitArgFrag(tv)) return false;
                            } else {
                                if (!self.emitArgFrag("\"")) return false;
                                if (!self.emitEscapedParamBody(val)) return false;
                                if (!self.emitArgFrag("\"")) return false;
                            }
                        } else {
                            if (!self.emitEscapedParamBody(val)) return false;
                            if (!self.emitArgFrag("\"")) return false;
                        }
                        self.consumeFront(pe + "</parameter>".len);
                        self.phase = .tool_in_fn;
                        continue;
                    }
                    if (is_eof) {
                        if (!self.tc_val_is_str) _ = self.emitArgFrag("\"");
                        _ = self.emitEscapedParamBody(buf);
                        _ = self.emitArgFrag("\"}");
                        self.tc_idx += 1;
                        self.tag_buf.clearRetainingCapacity();
                        break;
                    }
                    if (buf.len > 14) {
                        if (!self.tc_val_is_str) {
                            if (!self.emitArgFrag("\"")) return false;
                            self.tc_val_is_str = true;
                        }
                        const safe_n = buf.len - 14;
                        if (!self.emitEscapedParamBody(buf[0..safe_n])) return false;
                        self.consumeFront(safe_n);
                    }
                    break;
                },
                .tool_json_buf => {
                    break;
                },
            }
        }
        return true;
    }

    fn onToken(raw: *anyopaque, token_id: u32, piece: []const u8) bool {
        const self: *StreamCbCtx = @ptrCast(@alignCast(raw));
        if (self.capture_ids) self.token_ids.append(self.a, token_id) catch return false;
        self.accum.appendSlice(self.a, piece) catch return false;
        self.tok_count += 1;

        if (self.live_log and comptime hrx.is_supported) {
            const now = qpcNow();
            if (self.tok_count == 1) {
                self.first_tok_t = now;
                self.last_log_t = now;
                const ttft_ms = @as(f64, @floatFromInt(now - self.req_t0)) * 1000.0 / @as(f64, @floatFromInt(self.freq));
                logf("[live] req=#{d} | TTFT={d:.0}ms | streaming...\n", .{ self.req_num, ttft_ms });
            } else if ((now - self.last_log_t) * 1000 >= self.freq * 1500) {
                self.last_log_t = now;
                const dec_s = @as(f64, @floatFromInt(now - self.first_tok_t)) / @as(f64, @floatFromInt(self.freq));
                const tps = if (dec_s > 0.001) @as(f64, @floatFromInt(self.tok_count - 1)) / dec_s else 0.0;
                logf("[live] req=#{d} | {d} tok | {d:.2} tok/s | phase={s}\n", .{ self.req_num, self.tok_count, tps, self.phaseLabel() });
            }
        }

        for (self.stop_seqs) |st| {
            if (st.len > 0 and std.mem.endsWith(u8, self.accum.items, st)) {
                self.matched_stop_seq = st;
                self.accum.shrinkRetainingCapacity(self.accum.items.len - st.len);
                if (self.stream) {
                    if (self.utf8_len > 0) {
                        self.tag_buf.appendSlice(self.a, self.utf8_pending[0..self.utf8_len]) catch {};
                        self.utf8_len = 0;
                    }
                    self.tag_buf.appendSlice(self.a, piece) catch {};
                    if (st.len <= self.tag_buf.items.len) {
                        self.tag_buf.items.len -= st.len;
                    } else {
                        self.tag_buf.clearRetainingCapacity();
                    }
                }
                return false;
            }
        }

        if (!self.stream) return true;

        var stack_buf: [256]u8 = undefined;
        var heap_buf: ?[]u8 = null;
        defer if (heap_buf) |hb| self.a.free(hb);
        const tot_len = self.utf8_len + piece.len;
        const combined: []u8 = if (tot_len <= stack_buf.len) stack_buf[0..tot_len] else blk: {
            heap_buf = self.a.alloc(u8, tot_len) catch return false;
            break :blk heap_buf.?;
        };
        if (self.utf8_len > 0) @memcpy(combined[0..self.utf8_len], self.utf8_pending[0..self.utf8_len]);
        @memcpy(combined[self.utf8_len..tot_len], piece);

        const emit_len = completeUtf8PrefixLen(combined);
        const rem_len = tot_len - emit_len;
        self.utf8_len = rem_len;
        if (rem_len > 0) @memcpy(self.utf8_pending[0..rem_len], combined[emit_len..tot_len]);
        if (emit_len == 0) return true;

        self.tag_buf.appendSlice(self.a, combined[0..emit_len]) catch return false;
        return self.processTagBuf(false);
    }

    fn flushUtf8(self: *StreamCbCtx) void {
        if (!self.stream or self.disconnected) return;
        if (self.utf8_len > 0) {
            self.tag_buf.appendSlice(self.a, self.utf8_pending[0..self.utf8_len]) catch {};
            self.utf8_len = 0;
        }
        _ = self.processTagBuf(true);
    }
};

fn buildToolCallsJson(a: std.mem.Allocator, out: *std.ArrayList(u8), req_num: u64, calls: []const ParsedToolCall) !void {
    try out.append(a, '[');
    for (calls, 0..) |tc, i| {
        if (i > 0) try out.append(a, ',');
        var idb: [48]u8 = undefined;
        const cid = std.fmt.bufPrint(&idb, "call_{d}_{d}", .{ req_num, i }) catch unreachable;
        try out.appendSlice(a, "{\"index\":");
        var ib: [16]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&ib, "{d}", .{i}) catch unreachable);
        try out.appendSlice(a, ",\"id\":\"");
        try out.appendSlice(a, cid);
        try out.appendSlice(a, "\",\"type\":\"function\",\"function\":{\"name\":");
        try appendJsonEscaped(a, out, tc.name);
        try out.appendSlice(a, ",\"arguments\":");
        try appendJsonEscaped(a, out, tc.arguments);
        try out.appendSlice(a, "}}");
    }
    try out.append(a, ']');
}

/// Lock-free atomic spinlock (<50 ns critical sections for intrusive FIFO request queueing).
const SpinLock = struct {
    state: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    fn lock(self: *SpinLock) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.state.store(0, .release);
    }
};

/// Yielding/sleeping mutex (0% CPU while contended on 5s NPU inference).
const FutexMutex = struct {
    state: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    fn lock(self: *FutexMutex) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            if (comptime hrx.is_windows) {
                hrx.win.Sleep(1);
            } else {
                std.Thread.yield() catch {};
            }
        }
    }

    fn unlock(self: *FutexMutex) void {
        self.state.store(0, .release);
    }
};

pub const EngineErrorClass = struct {
    http_status: []const u8,
    error_type: []const u8,
    is_npu_error: bool,
};

pub fn classifyEngineError(err_name: []const u8) EngineErrorClass {
    if (std.mem.eql(u8, err_name, "HrxFailed")) {
        return .{ .http_status = "503 Service Unavailable", .error_type = "service_unavailable", .is_npu_error = true };
    }
    if (std.mem.eql(u8, err_name, "LoadLibraryFailed") or
        std.mem.eql(u8, err_name, "MissingSymbol") or
        std.mem.eql(u8, err_name, "VulkanSubmitFailed") or
        std.mem.eql(u8, err_name, "VulkanWaitFailed") or
        std.mem.eql(u8, err_name, "OutOfMemory"))
    {
        return .{ .http_status = "503 Service Unavailable", .error_type = "service_unavailable", .is_npu_error = false };
    }
    if (std.mem.eql(u8, err_name, "InvalidRequest") or
        std.mem.eql(u8, err_name, "MissingMessages") or
        std.mem.eql(u8, err_name, "InvalidJson") or
        std.mem.eql(u8, err_name, "SyntaxError") or
        std.mem.eql(u8, err_name, "UnexpectedEndOfInput") or
        std.mem.eql(u8, err_name, "UnexpectedToken") or
        std.mem.eql(u8, err_name, "DuplicateField") or
        std.mem.eql(u8, err_name, "UnknownField") or
        std.mem.eql(u8, err_name, "Overflow") or
        std.mem.eql(u8, err_name, "PromptTooLong") or
        std.mem.eql(u8, err_name, "MissingQuestions") or
        std.mem.eql(u8, err_name, "InvalidQuestions") or
        std.mem.eql(u8, err_name, "InvalidQuestion") or
        std.mem.eql(u8, err_name, "MissingInstructions") or
        std.mem.eql(u8, err_name, "MissingType") or
        std.mem.eql(u8, err_name, "InvalidType") or
        std.mem.eql(u8, err_name, "InvalidCriteria") or
        std.mem.eql(u8, err_name, "EmptyQuestionSpan") or
        std.mem.eql(u8, err_name, "EmptyOptionSpan") or
        std.mem.eql(u8, err_name, "TooManyTokens") or
        std.mem.eql(u8, err_name, "NoOptions") or
        std.mem.eql(u8, err_name, "MissingState") or
        std.mem.eql(u8, err_name, "MissingHeadPath") or
        std.mem.eql(u8, err_name, "SequenceTooLong"))
    {
        return .{ .http_status = "400 Bad Request", .error_type = "invalid_request_error", .is_npu_error = false };
    }
    return .{ .http_status = "500 Internal Server Error", .error_type = "server_error", .is_npu_error = false };
}

pub fn formatErrorJson(a: std.mem.Allocator, err_name: []const u8, detail: []const u8) !struct { http_status: []const u8, body: []u8 } {
    const cls = classifyEngineError(err_name);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"error\":{\"message\":");
    if (detail.len > 0) {
        var msg_buf: [640]u8 = undefined;
        const combined = std.fmt.bufPrint(&msg_buf, "{s}: {s}", .{ err_name, detail }) catch err_name;
        try appendJsonEscaped(a, &out, combined);
    } else {
        try appendJsonEscaped(a, &out, err_name);
    }
    try out.appendSlice(a, ",\"type\":");
    try appendJsonEscaped(a, &out, cls.error_type);
    try out.appendSlice(a, "}}");
    return .{ .http_status = cls.http_status, .body = try out.toOwnedSlice(a) };
}

pub const HealthTracker = struct {
    lock: SpinLock = .{},
    consecutive_hrx_errors: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    total_hrx_errors: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    stream_resets: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    degraded_threshold: u32 = 1,
    last_err_buf: [512]u8 = @splat(0),
    last_err_len: usize = 0,

    pub fn initFromEnv() HealthTracker {
        const thresh: u32 = @intCast(@max(@as(usize, 1), readEnvUsize("TRIHELIX_HEALTH_ERROR_THRESHOLD", 1)));
        return .{ .degraded_threshold = thresh };
    }

    pub fn recordSuccess(self: *HealthTracker) void {
        self.consecutive_hrx_errors.store(0, .release);
    }

    pub fn recordHrxError(self: *HealthTracker, detail: []const u8) void {
        _ = self.consecutive_hrx_errors.fetchAdd(1, .acq_rel);
        _ = self.total_hrx_errors.fetchAdd(1, .acq_rel);
        self.lock.lock();
        defer self.lock.unlock();
        const n = @min(detail.len, self.last_err_buf.len);
        if (n > 0) @memcpy(self.last_err_buf[0..n], detail[0..n]);
        self.last_err_len = n;
    }

    pub fn recordStreamReset(self: *HealthTracker) void {
        _ = self.stream_resets.fetchAdd(1, .acq_rel);
    }

    pub fn isDegraded(self: *const HealthTracker) bool {
        return self.consecutive_hrx_errors.load(.acquire) >= self.degraded_threshold;
    }

    pub fn httpStatus(self: *const HealthTracker) []const u8 {
        return if (self.isDegraded()) "503 Service Unavailable" else "200 OK";
    }

    pub fn statusLabel(self: *const HealthTracker) []const u8 {
        return if (self.isDegraded()) "degraded" else "ok";
    }

    pub fn copyLastError(self: *HealthTracker, out_buf: []u8) []const u8 {
        self.lock.lock();
        defer self.lock.unlock();
        const n = @min(self.last_err_len, out_buf.len);
        if (n > 0) @memcpy(out_buf[0..n], self.last_err_buf[0..n]);
        return out_buf[0..n];
    }

    pub fn appendTelemetryFields(self: *HealthTracker, a: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        const consec = self.consecutive_hrx_errors.load(.acquire);
        const total = self.total_hrx_errors.load(.acquire);
        const resets = self.stream_resets.load(.acquire);
        var eb: [512]u8 = undefined;
        const last_err = self.copyLastError(&eb);
        var num_buf: [160]u8 = undefined;
        const nums = std.fmt.bufPrint(&num_buf, ",\"consecutive_hrx_errors\":{d},\"total_hrx_errors\":{d},\"stream_resets\":{d},\"last_hrx_error\":", .{
            consec, total, resets,
        }) catch unreachable;
        try out.appendSlice(a, nums);
        try appendJsonEscaped(a, out, last_err);
    }
};

fn handleHrxFailure(ctx_opt: ?*hrx.Context, health: *HealthTracker, tag: []const u8, err_buf: *[512]u8) []const u8 {
    const detail = hrx.lastError(err_buf);
    health.recordHrxError(detail);
    logf("[{s}] HRX error (consecutive={d}): {s}\n", .{
        tag,
        health.consecutive_hrx_errors.load(.acquire),
        if (detail.len > 0) detail else "HrxFailed",
    });
    if (ctx_opt) |ctx| {
        if (ctx.resetStream()) |_| {
            health.recordStreamReset();
            logf("[{s}] HRX stream reset succeeded (total resets={d})\n", .{
                tag,
                health.stream_resets.load(.acquire),
            });
        } else |reset_err| {
            var rb: [512]u8 = undefined;
            const rdetail = hrx.lastError(&rb);
            logf("[{s}] HRX stream reset failed ({s}): {s}\n", .{
                tag,
                @errorName(reset_err),
                if (rdetail.len > 0) rdetail else "unknown",
            });
        }
    }
    return detail;
}

const WinJobHandle = if (hrx.is_supported) hrx.win.HANDLE else usize;
const WinSocket = if (hrx.is_supported) ws.SOCKET else usize;

const QueuedJob = struct {
    next: ?*QueuedJob = null,
    prompt_ids: []const u32,
    max_tokens: usize,
    sampling: qwen4_mtp.SamplingParams,
    cb_ctx: *StreamCbCtx,
    done_ev: WinJobHandle,
    res: qwen4_mtp.GenResult = undefined,
    err_name: ?[]const u8 = null,
    err_detail_buf: [512]u8 = @splat(0),
    err_detail_len: usize = 0,
    batched_mode: bool = false,

    fn setErrDetail(self: *QueuedJob, detail: []const u8) void {
        const n = @min(detail.len, self.err_detail_buf.len);
        if (n > 0) @memcpy(self.err_detail_buf[0..n], detail[0..n]);
        self.err_detail_len = n;
    }

    fn errDetail(self: *const QueuedJob) []const u8 {
        return self.err_detail_buf[0..self.err_detail_len];
    }
};

const JobFifo = struct {
    qlock: SpinLock = .{},
    head: ?*QueuedJob = null,
    tail: ?*QueuedJob = null,
    count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    fn push(self: *JobFifo, job: *QueuedJob) void {
        job.next = null;
        self.qlock.lock();
        if (self.tail) |t| {
            t.next = job;
            self.tail = job;
        } else {
            self.head = job;
            self.tail = job;
        }
        _ = self.count.fetchAdd(1, .release);
        self.qlock.unlock();
    }

    fn pop(self: *JobFifo) ?*QueuedJob {
        self.qlock.lock();
        defer self.qlock.unlock();
        const j = self.head orelse return null;
        self.head = j.next;
        if (self.head == null) self.tail = null;
        j.next = null;
        _ = self.count.fetchSub(1, .release);
        return j;
    }
};

const ServerShared = struct {
    a: std.mem.Allocator,
    srv: WinSocket,
    ctx: *hrx.Context,
    eng: *qwen4_mtp.Qwen4MtpEngine,
    health: HealthTracker,
    freq: i64,
    no_think: bool,
    think_as_content: bool,
    live_log: bool,
    default_temp: f32,
    default_top_p: f32,
    default_min_p: f32,
    default_rep: f32,
    batch_wait_ms: u32,
    max_client_threads: u32 = DEFAULT_MAX_CLIENT_THREADS,
    req_counter: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    active_reqs: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    active_threads: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    fifo: JobFifo = .{},
    wake_ev: WinJobHandle,

    fn enqueue(self: *ServerShared, job: *QueuedJob) void {
        self.fifo.push(job);
        if (comptime hrx.is_supported) {
            _ = hrx.win.SetEvent(self.wake_ev);
        }
    }
};

fn handleClientConn(shared: *ServerShared, client: WinSocket) !void {
    if (comptime !hrx.is_supported) return;
    const a = shared.a;
    const eng = shared.eng;
    defer _ = ws.closesocket(client);

    const opt_one: i32 = 1;
    _ = sockSetOpt(client, ws.IPPROTO_TCP, ws.TCP_NODELAY, std.mem.asBytes(&opt_one), @sizeOf(i32));
    setSocketRecvTimeoutMs(client, DEFAULT_RECV_TIMEOUT_MS);

    var req = readHttpRequest(a, client) orelse return;
    defer req.deinit(a);
    const method = req.method;
    const path = req.path;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        _ = sendAll(client, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        const act = shared.active_reqs.load(.acquire);
        const qd = shared.fifo.count.load(.acquire);
        var hb: [384]u8 = undefined;
        const head = std.fmt.bufPrint(
            &hb,
            "{{\"status\":\"{s}\",\"engine\":\"trihelix\",\"version\":\"1.0.0\",\"model\":\"qwen4-35b-a3b\",\"ctx\":{d},\"max_batch_slots\":{d},\"active_requests\":{d},\"queued_requests\":{d},\"gpu_used_pct\":0",
            .{ shared.health.statusLabel(), eng.max_ctx, qwen4_mtp.MAX_CONC_SLOTS, act, qd },
        ) catch "{";
        try out.appendSlice(a, head);
        try shared.health.appendTelemetryFields(a, &out);
        try out.append(a, '}');
        sendHttpJson(a, client, shared.health.httpStatus(), out.items);
        return;
    }

    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        var mb: [512]u8 = undefined;
        const ms = std.fmt.bufPrint(
            &mb,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":1733300000,\"owned_by\":\"trihelix\",\"context_window\":{d},\"trihelix\":{{\"engine\":\"xdna2-npu\",\"capabilities\":[\"chat\",\"streaming\",\"reasoning\",\"engram\"],\"recommended_role\":\"implementor\",\"dflash2\":{}}}}}]}}",
            .{ eng.max_ctx, eng.mtp_k > 0 },
        ) catch "{}";
        sendHttpJson(a, client, "200 OK", ms);
        return;
    }

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/stats")) {
        sendStatsJson(a, client);
        return;
    }

    if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/messages/count_tokens") or std.mem.eql(u8, path, "/messages/count_tokens"))) {
        var preq = parseAnthropicRequest(a, req.body, true) catch {
            sendHttpJson(a, client, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Invalid Anthropic request JSON\"}}");
            return;
        };
        defer preq.deinit(a);
        const chat_msgs = try a.alloc(tok_mod.Tokenizer.ChatMessage, preq.messages.len);
        defer a.free(chat_msgs);
        for (preq.messages, 0..) |m, i| chat_msgs[i] = .{ .role = m.role, .content = m.content };
        const req_no_think = if (preq.enable_thinking) |et| !et else shared.no_think;
        const prompt_ids = try eng.tok.encodeQwenMessages(chat_msgs, req_no_think);
        defer a.free(prompt_ids);
        var cb: [64]u8 = undefined;
        const cj = std.fmt.bufPrint(&cb, "{{\"input_tokens\":{d}}}", .{prompt_ids.len}) catch "{\"input_tokens\":0}";
        sendHttpJson(a, client, "200 OK", cj);
        return;
    }

    const is_openai_chat = std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/chat/completions");
    const is_anthropic_msg = std.mem.eql(u8, path, "/v1/messages") or std.mem.eql(u8, path, "/messages");
    if (std.mem.eql(u8, method, "POST") and (is_openai_chat or is_anthropic_msg)) {
        const decoded_body = req.body;

        var preq = (if (is_anthropic_msg) parseAnthropicRequest(a, decoded_body, false) else parseOpenAiRequest(a, decoded_body)) catch {
            const err_j = if (is_anthropic_msg)
                "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Invalid JSON or missing messages array\"}}"
            else
                "{\"error\":{\"message\":\"Invalid JSON or missing messages array\",\"type\":\"invalid_request_error\"}}";
            sendHttpJson(a, client, "400 Bad Request", err_j);
            return;
        };
        defer preq.deinit(a);

        const req_num = shared.req_counter.fetchAdd(1, .monotonic) + 1;
        var id_buf: [48]u8 = undefined;
        const req_id = if (is_anthropic_msg)
            (std.fmt.bufPrint(&id_buf, "msg_trihelix_{d}", .{req_num}) catch "msg_trihelix")
        else
            (std.fmt.bufPrint(&id_buf, "chatcmpl-trihelix-{d}", .{req_num}) catch "chatcmpl-trihelix");

        debugDump(req_num, "request.json", decoded_body);

        const chat_msgs = try a.alloc(tok_mod.Tokenizer.ChatMessage, preq.messages.len);
        defer a.free(chat_msgs);
        for (preq.messages, 0..) |m, i| chat_msgs[i] = .{ .role = m.role, .content = m.content };

        const req_no_think = if (preq.enable_thinking) |et| !et else shared.no_think;
        const prompt_ids = try eng.tok.encodeQwenMessages(chat_msgs, req_no_think);
        defer a.free(prompt_ids);

        if (preq.stream) {
            const sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n";
            if (!sendAll(client, sse_hdr)) return;

            if (is_anthropic_msg) {
                if (!AnthropicSseState.sendMessageStart(a, client, req_id, preq.model, prompt_ids.len, 0)) return;
            } else {
                var r0: std.ArrayList(u8) = .empty;
                defer r0.deinit(a);
                try r0.appendSlice(a, "data: {\"id\":\"");
                try r0.appendSlice(a, req_id);
                try r0.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"created\":1733300000,\"model\":");
                try appendJsonEscaped(a, &r0, preq.model);
                try r0.appendSlice(a, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
                if (!sendAll(client, r0.items)) return;
            }
        }

        const req_t0 = qpcNow();
        if (shared.live_log) {
            logf("[live] req=#{d} POST {s} | prompt={d} tok | queued...\n", .{ req_num, path, prompt_ids.len });
        }

        var max_stop_len: usize = 0;
        for (preq.stop_seqs) |st| max_stop_len = @max(max_stop_len, st.len);
        const stop_guard: usize = if (max_stop_len > 1) max_stop_len - 1 else 0;
        const starts_in_think = (!req_no_think and eng.tok.piece_to_id.get("<think>") != null);

        var cb_ctx = StreamCbCtx{
            .a = a,
            .sock = client,
            .req_id = req_id,
            .req_num = req_num,
            .model = preq.model,
            .stream = preq.stream,
            .has_tools = preq.has_tools,
            .think_as_content = shared.think_as_content,
            .live_log = shared.live_log,
            .freq = shared.freq,
            .req_t0 = req_t0,
            .capture_ids = preq.return_token_ids,
            .stop_seqs = preq.stop_seqs,
            .stop_guard = stop_guard,
            .is_anthropic = is_anthropic_msg,
            .phase = if (starts_in_think) .thinking else .normal,
            .accum = .empty,
        };
        defer cb_ctx.deinit();

        const done_ev = hrx.win.CreateEventA(null, 1, 0, null) orelse return;
        defer _ = hrx.win.CloseHandle(done_ev);

        const eff_temp = preq.temperature orelse shared.default_temp;
        var job = QueuedJob{
            .prompt_ids = prompt_ids,
            .max_tokens = preq.max_tokens,
            .sampling = .{
                .temperature = eff_temp,
                .top_p = preq.top_p orelse shared.default_top_p,
                .min_p = shared.default_min_p,
                .repeat_penalty = preq.repeat_penalty orelse (if (eff_temp <= 0.01) @as(f32, 1.0) else shared.default_rep),
                .repeat_last_n = 128,
                .no_drafts = preq.no_drafts,
            },
            .cb_ctx = &cb_ctx,
            .done_ev = done_ev,
        };

        shared.enqueue(&job);
        _ = hrx.win.WaitForSingleObject(done_ev, hrx.win.INFINITE);

        if (job.err_name) |ename| {
            if (!preq.stream) {
                if (formatErrorJson(a, ename, job.errDetail())) |fe| {
                    defer a.free(fe.body);
                    sendHttpJson(a, client, fe.http_status, fe.body);
                } else |_| {
                    const cls = classifyEngineError(ename);
                    sendHttpJson(a, client, cls.http_status, "{\"error\":{\"message\":\"Generation error\",\"type\":\"server_error\"}}");
                }
            }
            return;
        }

        const res = job.res;
        recordSpecStats(
            res.prompt_tokens,
            res.completion_tokens,
            res.prof.verify_steps,
            res.drafted + res.suffix_drafted,
            res.accepted + res.suffix_accepted,
            0,
            if (res.prof.draft_us >= 0 and res.prof.draft_us < 1.8e19) @intFromFloat(res.prof.draft_us) else 0,
            0,
            0,
            (res.drafted + res.suffix_drafted) > 0,
        );
        const acc_pct = if (res.drafted > 0) 100.0 * @as(f64, @floatFromInt(res.accepted)) / @as(f64, @floatFromInt(res.drafted)) else 0.0;
        const mode_tag = if (job.batched_mode) (if (res.drafted > 0) "BATCH-MTP" else "BATCH-4") else if (eng.dflash != null) "DFlash2-B8" else "MTP-1";
        logf("[serve] 200 POST {s} mode={s} stream={s} | prompt={d} (cached={d}) | gen={d} tok | TTFT={d:.0}ms | {d:.2} tok/s | acc={d:.1}%\n", .{
            path, mode_tag, if (preq.stream) "true" else "false", res.prompt_tokens, res.cached_tokens,
            res.completion_tokens, res.ttft_ms, res.decode_tps, acc_pct,
        });

        cb_ctx.flushUtf8();
        debugDump(req_num, "output.txt", cb_ctx.accum.items);
        if (cb_ctx.disconnected) return;

        var split_th = splitThinking(cb_ctx.accum.items);
        if (starts_in_think and split_th.reasoning.len == 0 and std.mem.indexOf(u8, cb_ctx.accum.items, "</think>") == null) {
            split_th = .{ .reasoning = std.mem.trim(u8, cb_ctx.accum.items, " \t\r\n"), .rest = "" };
        }
        var parsed_out: ?ParsedCompletion = null;
        defer if (parsed_out) |*po| po.deinit(a);
        if (preq.has_tools) {
            parsed_out = try parseToolCalls(a, split_th.rest);
        }
        const has_tc = (cb_ctx.streamed_tc_count > 0) or (parsed_out != null and parsed_out.?.tool_calls.len > 0);
        const final_reason = if (has_tc) "tool_calls" else res.finish_reason;

        if (is_anthropic_msg) {
            const anth_stop = mapAnthropicStopReason(has_tc, cb_ctx.matched_stop_seq, res.finish_reason);
            const tcs: []const ParsedToolCall = if (parsed_out) |po| po.tool_calls else &.{};
            const clean_txt: []const u8 = if (parsed_out) |po| po.clean_text else split_th.rest;
            if (preq.stream) {
                for (tcs, 0..) |tc, ti| {
                    _ = cb_ctx.anth_sse.emitToolUse(a, client, req_num, ti, tc);
                }
                _ = cb_ctx.anth_sse.sendMessageEnd(a, client, anth_stop, cb_ctx.matched_stop_seq, res.completion_tokens);
            } else {
                const aj = try buildAnthropicMessageJson(
                    a,
                    req_id,
                    preq.model,
                    split_th.reasoning,
                    clean_txt,
                    tcs,
                    req_num,
                    anth_stop,
                    cb_ctx.matched_stop_seq,
                    res.prompt_tokens,
                    res.cached_tokens,
                    res.completion_tokens,
                );
                defer a.free(aj);
                sendHttpJson(a, client, "200 OK", aj);
            }
            return;
        }

        if (preq.stream) {
            if (cb_ctx.streamed_tc_count == 0 and parsed_out != null and parsed_out.?.tool_calls.len > 0) {
                var tcb: std.ArrayList(u8) = .empty;
                defer tcb.deinit(a);
                try tcb.appendSlice(a, "data: {\"id\":\"");
                try tcb.appendSlice(a, req_id);
                try tcb.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"created\":1733300000,\"model\":");
                try appendJsonEscaped(a, &tcb, preq.model);
                try tcb.appendSlice(a, ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":");
                try buildToolCallsJson(a, &tcb, req_num, parsed_out.?.tool_calls);
                try tcb.appendSlice(a, "},\"finish_reason\":null}]}\n\n");
                _ = sendAll(client, tcb.items);
            }
            var fin: std.ArrayList(u8) = .empty;
            defer fin.deinit(a);
            try fin.appendSlice(a, "data: {\"id\":\"");
            try fin.appendSlice(a, req_id);
            try fin.appendSlice(a, "\",\"object\":\"chat.completion.chunk\",\"created\":1733300000,\"model\":");
            try appendJsonEscaped(a, &fin, preq.model);
            var ub: [512]u8 = undefined;
            const us = std.fmt.bufPrint(&ub, ",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_ms\":{d:.1},\"predicted_ms\":{d:.1},\"predicted_per_second\":{d:.2},\"cached_tokens\":{d}}}}}\n\ndata: [DONE]\n\n", .{
                final_reason, res.prompt_tokens, res.completion_tokens, res.prompt_tokens + res.completion_tokens, res.cached_tokens,
                res.ttft_ms, res.decode_ms, res.decode_tps, res.cached_tokens,
            }) catch unreachable;
            try fin.appendSlice(a, us);
            if (preq.return_token_ids) {
                const done = "data: [DONE]\n\n";
                if (std.mem.endsWith(u8, fin.items, done)) fin.items.len -= done.len;
                try fin.appendSlice(a, "data: {\"object\":\"chat.completion.chunk\",\"choices\":[],");
                try appendTokenIdsJson(a, &fin, cb_ctx.token_ids.items);
                try fin.appendSlice(a, "}\n\n");
                try fin.appendSlice(a, done);
            }
            _ = sendAll(client, fin.items);
        } else {
            var jb: std.ArrayList(u8) = .empty;
            defer jb.deinit(a);
            try jb.appendSlice(a, "{\"id\":\"");
            try jb.appendSlice(a, req_id);
            try jb.appendSlice(a, "\",\"object\":\"chat.completion\",\"created\":1733300000,\"model\":");
            try appendJsonEscaped(a, &jb, preq.model);
            try jb.appendSlice(a, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",");
            if (split_th.reasoning.len > 0) {
                try jb.appendSlice(a, "\"reasoning_content\":");
                try appendJsonEscaped(a, &jb, split_th.reasoning);
                try jb.append(a, ',');
            }
            try jb.appendSlice(a, "\"content\":");
            if (has_tc and parsed_out != null and parsed_out.?.clean_text.len == 0) {
                try jb.appendSlice(a, "null");
            } else {
                try appendJsonEscaped(a, &jb, if (parsed_out) |po| po.clean_text else split_th.rest);
            }
            if (has_tc and parsed_out != null and parsed_out.?.tool_calls.len > 0) {
                try jb.appendSlice(a, ",\"tool_calls\":");
                try buildToolCallsJson(a, &jb, req_num, parsed_out.?.tool_calls);
            }
            var tail: [448]u8 = undefined;
            const ts = std.fmt.bufPrint(&tail, "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.1},\"predicted_ms\":{d:.1},\"predicted_per_second\":{d:.2},\"cached_tokens\":{d}}}}}", .{
                final_reason, res.prompt_tokens, res.cached_tokens, res.completion_tokens, res.prompt_tokens + res.completion_tokens,
                res.ttft_ms, res.decode_ms, res.decode_tps, res.cached_tokens,
            }) catch unreachable;
            try jb.appendSlice(a, ts);
            if (preq.return_token_ids) {
                if (jb.items.len > 0 and jb.items[jb.items.len - 1] == '}') jb.items.len -= 1;
                try jb.append(a, ',');
                try appendTokenIdsJson(a, &jb, cb_ctx.token_ids.items);
                try jb.append(a, '}');
            }
            sendHttpJson(a, client, "200 OK", jb.items);
        }
        return;
    }

    sendHttpJson(a, client, "404 Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}");
}

fn clientThreadMain(shared: *ServerShared, client: WinSocket) void {
    defer _ = shared.active_threads.fetchSub(1, .acq_rel);
    handleClientConn(shared, client) catch {};
}

fn acceptLoopMain(shared: *ServerShared) void {
    if (comptime !hrx.is_supported) return;
    while (true) {
        const client = sockAccept(shared.srv, null, null);
        if (client == ws.INVALID_SOCKET) continue;
        if (shared.active_threads.load(.acquire) >= shared.max_client_threads) {
            sendHttpJson(shared.a, client, "503 Service Unavailable", "{\"error\":{\"message\":\"Server busy (too many concurrent clients)\",\"type\":\"service_unavailable\"}}");
            _ = ws.closesocket(client);
            continue;
        }
        _ = shared.active_threads.fetchAdd(1, .acq_rel);
        if (std.Thread.spawn(.{}, clientThreadMain, .{ shared, client })) |th| {
            th.detach();
        } else |_| {
            _ = shared.active_threads.fetchSub(1, .acq_rel);
            _ = ws.closesocket(client);
        }
    }
}

fn startSlotWithJob(eng: *qwen4_mtp.Qwen4MtpEngine, shared: *ServerShared, slot_idx: usize, job: *QueuedJob, active_count: *usize) void {
    if (comptime !hrx.is_supported) return;
    if (job.cb_ctx.disconnected or isSocketClosed(job.cb_ctx.sock)) {
        job.cb_ctx.disconnected = true;
        job.err_name = "ClientDisconnected";
        _ = hrx.win.SetEvent(job.done_ev);
        return;
    }
    job.batched_mode = true;
    _ = shared.active_reqs.fetchAdd(1, .release);
    eng.prefillConcSlot(
        slot_idx,
        job.prompt_ids,
        job.max_tokens,
        job.sampling,
        @ptrCast(job.cb_ctx),
        StreamCbCtx.onToken,
        @ptrCast(job),
    ) catch |err| {
        eng.conc_slots[slot_idx].active = false;
        eng.conc_slots[slot_idx].user_job = null;
        job.err_name = @errorName(err);
        if (err == error.HrxFailed) {
            var eb: [512]u8 = undefined;
            job.setErrDetail(handleHrxFailure(shared.ctx, &shared.health, "serve", &eb));
        }
        _ = shared.active_reqs.fetchSub(1, .release);
        _ = hrx.win.SetEvent(job.done_ev);
        return;
    };

    if (eng.conc_slots[slot_idx].active) {
        active_count.* += 1;
    } else {
        shared.health.recordSuccess();
        eng.conc_slots[slot_idx].user_job = null;
        job.res = eng.slotGenResult(slot_idx);
        _ = shared.active_reqs.fetchSub(1, .release);
        _ = hrx.win.SetEvent(job.done_ev);
    }
}

/// Start the async OpenAI-compatible HTTP/1.1 + SSE server backed by `Qwen4MtpEngine` with
/// 4-Slot Continuous Iteration-Level Batching (`c = 1` MTP speculative + `c = 2..8+` batched NPU+VNNI!).
pub fn serveQwen4(
    a: std.mem.Allocator,
    ctx: *hrx.Context,
    freq: i64,
    univ_b4_dir: []const u8,
    gguf_path: [*:0]const u8,
    engram_path: ?[*:0]const u8,
    host: []const u8,
    port: u16,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;

    // 1. Load model ONCE into XDNA 2 NPU + Zen 5 RAM (default ctx=65536; set TRIHELIX_CTX=262144 for full 256K!)
    const eng = try qwen4_mtp.Qwen4MtpEngine.init(a, ctx, freq, univ_b4_dir, gguf_path, engram_path, 65536);
    defer eng.deinit();

    const no_think = !readEnvBool("TRIHELIX_THINK", false);
    const think_as_content = readEnvBool("TRIHELIX_THINK_AS_CONTENT", false);
    const live_log = readEnvBool("TRIHELIX_LIVE_LOG", true);
    g_debug_requests = readEnvBool("TRIHELIX_DEBUG_REQUESTS", false);
    if (g_debug_requests) logf("[debug] TRIHELIX_DEBUG_REQUESTS=1: dumping raw requests and outputs to ./trihelix-debug/\n", .{});
    const default_temp = readEnvF32("TRIHELIX_TEMP", 0.6);
    const default_top_p = readEnvF32("TRIHELIX_TOP_P", 0.95);
    const default_min_p = readEnvF32("TRIHELIX_MIN_P", 0.05);
    const default_rep = readEnvF32("TRIHELIX_REPEAT_PENALTY", 1.05);
    const batch_wait_ms: u32 = @intCast(@min(@as(usize, 50), readEnvUsize("TRIHELIX_BATCH_WAIT_MS", 6)));
    const max_client_threads: u32 = @intCast(@max(@as(usize, 1), readEnvUsize("TRIHELIX_MAX_CLIENTS", DEFAULT_MAX_CLIENT_THREADS)));

    // 2. Initialize TCP listener (WinSock2 on Windows / POSIX on Linux)
    var wsa: ws.WSAData = undefined;
    if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketFailed;
    defer _ = ws.closesocket(srv);

    const opt_one: i32 = 1;
    _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, std.mem.asBytes(&opt_one), @sizeOf(i32));

    var addr = ws.SockAddrIn{
        .sin_family = @intCast(ws.AF_INET),
        .sin_port = ws.htons(port),
        .sin_addr = parseIpv4(host),
    };
    if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (sockListen(srv, 128) != 0) return error.ListenFailed;

    const wake_ev = hrx.win.CreateEventA(null, 0, 0, null) orelse return error.OutOfMemory;
    defer _ = hrx.win.CloseHandle(wake_ev);

    var shared = ServerShared{
        .a = a,
        .srv = srv,
        .ctx = ctx,
        .eng = eng,
        .health = HealthTracker.initFromEnv(),
        .freq = freq,
        .no_think = no_think,
        .think_as_content = think_as_content,
        .live_log = live_log,
        .default_temp = default_temp,
        .default_top_p = default_top_p,
        .default_min_p = default_min_p,
        .default_rep = default_rep,
        .batch_wait_ms = batch_wait_ms,
        .max_client_threads = max_client_threads,
        .wake_ev = wake_ev,
    };

    const acc_th = try std.Thread.spawn(.{}, acceptLoopMain, .{&shared});
    acc_th.detach();

    logf("\n====================================================================\n", .{});
    logf("  TriHelix v1.0.0 OpenAI API Server READY (4-Slot Batching + c=2 B=4 MTP + Rare-Tail + Tri-Engine!)\n", .{});
    logf("  Listening : http://{s}:{d}\n", .{ host, port });
    logf("  Endpoints : GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/messages\n", .{});
    logf("  Model     : qwen4-35b-a3b (ctx={d}, slots={d}x{d}, no_think={s}, temp={d:.2}, top_p={d:.2}, rep={d:.2})\n", .{
        eng.max_ctx, qwen4_mtp.MAX_CONC_SLOTS, eng.max_ctx / qwen4_mtp.MAX_CONC_SLOTS,
        if (no_think) "true" else "false", default_temp, default_top_p, default_rep,
    });
    const display_host = if (std.mem.eql(u8, host, "0.0.0.0") or std.mem.eql(u8, host, "*")) "127.0.0.1" else host;
    logf("  Example   : curl -s http://{s}:{d}/v1/chat/completions -H \"Content-Type: application/json\" -d '{{\"model\":\"qwen4-35b-a3b\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'\n", .{ display_host, port });
    logf("====================================================================\n", .{});

    // 3. Main-thread Engine Scheduler Loop (0.00% idle CPU -> c=1 MTP speculative -> c=2..8+ 4-Slot Continuous Batching!)
    while (true) {
        if (shared.fifo.count.load(.acquire) == 0) {
            eng.pool.setIdle(true);
            while (shared.fifo.count.load(.acquire) == 0) {
                _ = hrx.win.WaitForSingleObject(wake_ev, hrx.win.INFINITE);
            }
            eng.pool.setIdle(false);
        }

        // Brief micro-batch coalesce window when waking from idle so simultaneous c=2..8 arrivals batch from token 0!
        if (batch_wait_ms > 0 and shared.fifo.count.load(.acquire) < qwen4_mtp.MAX_CONC_SLOTS) {
            var w_ms: u32 = 0;
            while (w_ms < batch_wait_ms and shared.fifo.count.load(.acquire) < qwen4_mtp.MAX_CONC_SLOTS) : (w_ms += 1) {
                hrx.win.Sleep(1);
            }
        }

        const first_job = shared.fifo.pop() orelse continue;

        // Fast solo path (`c = 1`): full single-stream `blk.40` MTP K=1 + SuffixIndex + 16-slot prefix cache!
        if (shared.fifo.count.load(.acquire) == 0) {
            _ = shared.active_reqs.fetchAdd(1, .release);
            eng.sampling = first_job.sampling;
            if (eng.generate(first_job.prompt_ids, first_job.max_tokens, @ptrCast(first_job.cb_ctx), StreamCbCtx.onToken)) |res| {
                shared.health.recordSuccess();
                first_job.res = res;
                first_job.batched_mode = false;
            } else |err| {
                first_job.err_name = @errorName(err);
                if (err == error.HrxFailed) {
                    var eb: [512]u8 = undefined;
                    first_job.setErrDetail(handleHrxFailure(shared.ctx, &shared.health, "serve", &eb));
                }
            }
            _ = shared.active_reqs.fetchSub(1, .release);
            _ = hrx.win.SetEvent(first_job.done_ev);
            continue;
        }

        // Concurrent path (`c = 2..8+`): 4-Slot Orca/vLLM Continuous Iteration-Level Batching!
        var active_count: usize = 0;
        startSlotWithJob(eng, &shared, 0, first_job, &active_count);
        for (1..qwen4_mtp.MAX_CONC_SLOTS) |si| {
            if (shared.fifo.pop()) |nxt| {
                startSlotWithJob(eng, &shared, si, nxt, &active_count);
            } else break;
        }

        while (true) {
            // Refill any freed slot immediately from the async queue (unless active_count==0 and only 1 straggler remains -> let MTP handle it!)
            if (shared.fifo.count.load(.acquire) > 0) {
                if (active_count == 0 and shared.fifo.count.load(.acquire) == 1) break;
                for (0..qwen4_mtp.MAX_CONC_SLOTS) |si| {
                    if (!eng.conc_slots[si].active) {
                        if (shared.fifo.pop()) |nxt| {
                            startSlotWithJob(eng, &shared, si, nxt, &active_count);
                        } else break;
                    }
                }
            }
            if (active_count == 0) break;

            _ = eng.stepActiveConcSlots() catch |err| {
                var eb: [512]u8 = undefined;
                const detail: []const u8 = if (err == error.HrxFailed)
                    handleHrxFailure(shared.ctx, &shared.health, "serve", &eb)
                else
                    "";
                for (0..qwen4_mtp.MAX_CONC_SLOTS) |si| {
                    if (eng.conc_slots[si].user_job) |uj| {
                        const fail_job: *QueuedJob = @ptrCast(@alignCast(uj));
                        eng.conc_slots[si].active = false;
                        eng.conc_slots[si].user_job = null;
                        fail_job.err_name = @errorName(err);
                        if (detail.len > 0) fail_job.setErrDetail(detail);
                        _ = shared.active_reqs.fetchSub(1, .release);
                        _ = hrx.win.SetEvent(fail_job.done_ev);
                    }
                }
                active_count = 0;
                break;
            };
            shared.health.recordSuccess();

            for (0..qwen4_mtp.MAX_CONC_SLOTS) |si| {
                if (eng.conc_slots[si].user_job) |uj| {
                    const slot_job: *QueuedJob = @ptrCast(@alignCast(uj));
                    if (eng.conc_slots[si].active and (slot_job.cb_ctx.disconnected or isSocketClosed(slot_job.cb_ctx.sock))) {
                        slot_job.cb_ctx.disconnected = true;
                        eng.conc_slots[si].active = false;
                    }
                    if (!eng.conc_slots[si].active) {
                        eng.conc_slots[si].user_job = null;
                        slot_job.res = eng.slotGenResult(si);
                        slot_job.batched_mode = true;
                        _ = shared.active_reqs.fetchSub(1, .release);
                        active_count -= 1;
                        _ = hrx.win.SetEvent(slot_job.done_ev);
                    }
                }
            }
        }
    }
}
fn handleInkling2Conn(
    a: std.mem.Allocator,
    npu_ctx: ?*hrx.Context,
    freq: i64,
    eng: *inkling2_npu.Inkling2Engine,
    drafter: ?*inkling2_dflash2.Inkling2DFlash2,
    d_st: *?inkling2_dflash2.Inkling2DFlash2State,
    health: *HealthTracker,
    cli: WinSocket,
    id_sys: u32,
    id_usr: u32,
    id_mdl: u32,
    id_txt: u32,
    id_end: u32,
) !void {
    defer _ = ws.closesocket(cli);
    const yes: c_int = 1;
    _ = sockSetOpt(cli, ws.IPPROTO_TCP, ws.TCP_NODELAY, @ptrCast(&yes), @sizeOf(c_int));
    setSocketRecvTimeoutMs(cli, DEFAULT_RECV_TIMEOUT_MS);

    var req_http = readHttpRequest(a, cli) orelse return;
    defer req_http.deinit(a);
    const method = req_http.method;
    const path = req_http.path;
    const body = req_http.body;

    const sendBytes = struct {
        fn f(s: ws.SOCKET, data: []const u8) void {
            _ = sendAll(s, data);
        }
    }.f;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        sendBytes(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var hb: [256]u8 = undefined;
        const head = std.fmt.bufPrint(&hb, "{{\"status\":\"{s}\",\"engine\":\"trihelix\",\"version\":\"1.0.0\",\"model\":\"inkling-2-mini\",\"dflash2\":{},\"npu\":{}", .{
            health.statusLabel(), drafter != null, eng.npu != null,
        }) catch "{";
        try out.appendSlice(a, head);
        try health.appendTelemetryFields(a, &out);
        try out.append(a, '}');
        sendHttpJson(a, cli, health.httpStatus(), out.items);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        var mb: [512]u8 = undefined;
        const ms = std.fmt.bufPrint(
            &mb,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"inkling-2-mini\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"trihelix\":{{\"engine\":\"{s}\",\"capabilities\":[\"chat\",\"streaming\"],\"recommended_role\":\"implementor\",\"dflash2\":{}}}}}]}}",
            .{ if (eng.npu != null) "xdna2-npu" else "avx512-cpu", drafter != null },
        ) catch "{}";
        sendHttpJson(a, cli, "200 OK", ms);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/stats")) {
        sendStatsJson(a, cli);
        return;
    }
    if (!std.mem.eql(u8, method, "POST") or (!std.mem.eql(u8, path, "/v1/chat/completions") and !std.mem.eql(u8, path, "/chat/completions"))) {
        sendBytes(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    var req = parseOpenAiRequest(a, body) catch {
        sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON or missing messages array\",\"type\":\"invalid_request_error\"}}");
        return;
    };
    defer req.deinit(a);

    var ids = std.ArrayList(u32).empty;
    defer ids.deinit(a);
    var has_sys = false;
    for (req.messages) |m| {
        if (std.mem.eql(u8, m.role, "system")) {
            has_sys = true;
            try ids.append(a, id_sys);
            try ids.append(a, id_txt);
            try eng.tok.encodeText(m.content, &ids);
            try ids.append(a, id_end);
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            try ids.append(a, id_mdl);
            try ids.append(a, id_txt);
            try eng.tok.encodeText(m.content, &ids);
            try ids.append(a, id_end);
        } else {
            try ids.append(a, id_usr);
            try ids.append(a, id_txt);
            try eng.tok.encodeText(m.content, &ids);
            try ids.append(a, id_end);
        }
    }
    if (!has_sys) {
        var sys_ids = std.ArrayList(u32).empty;
        defer sys_ids.deinit(a);
        try sys_ids.append(a, id_sys);
        try sys_ids.append(a, id_txt);
        try eng.tok.encodeText("Thinking effort level: 0", &sys_ids);
        try sys_ids.append(a, id_end);
        try sys_ids.appendSlice(a, ids.items);
        ids.clearRetainingCapacity();
        try ids.appendSlice(a, sys_ids.items);
    }
    try ids.append(a, id_mdl);
    try ids.append(a, id_txt);

    if (req.stream) {
        sendBytes(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        const SseCtx = struct {
            a: std.mem.Allocator,
            s: ws.SOCKET,
            capture_ids: bool = false,
            token_ids: std.ArrayList(u32) = .empty,
            fn onTok(raw: *anyopaque, token_id: u32, piece: []const u8) void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.capture_ids) c.token_ids.append(c.a, token_id) catch {};
                var jbuf = std.ArrayList(u8).empty;
                defer jbuf.deinit(c.a);
                jbuf.appendSlice(c.a, "data: {\"id\":\"chatcmpl-inkling2\",\"object\":\"chat.completion.chunk\",\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"") catch return;
                appendJsonEscaped(c.a, &jbuf, piece) catch return;
                jbuf.appendSlice(c.a, "},\"finish_reason\":null}]}\n\n") catch return;
                _ = sendAll(c.s, jbuf.items);
            }
        };
        var sctx = SseCtx{ .a = a, .s = cli, .capture_ids = req.return_token_ids };
        defer if (sctx.capture_ids) sctx.token_ids.deinit(a);
        const gs = inkling2_dflash2.generateInkling2Mtp(a, freq, eng, drafter, if (d_st.* != null) &d_st.*.? else null, ids.items, req.max_tokens, id_end, &sctx, SseCtx.onTok, req.no_drafts) catch |err| {
            if (err == error.HrxFailed) {
                var eb: [512]u8 = undefined;
                _ = handleHrxFailure(npu_ctx, health, "serve-inkling2", &eb);
            }
            logf("[serve-inkling2] error: {s}\n", .{@errorName(err)});
            return;
        };
        health.recordSuccess();
        recordSpecStats(gs.prompt_tokens, gs.gen_tokens, gs.draft_steps, gs.drafted_total, gs.accepted_total, 0, @intFromFloat(gs.draft_ms * 1000.0), @intFromFloat(gs.verify_ms * 1000.0), 0, gs.drafted_total > 0);
        if (req.return_token_ids) {
            var fb: std.ArrayList(u8) = .empty;
            defer fb.deinit(a);
            try fb.appendSlice(a, "data: {\"id\":\"chatcmpl-inkling2\",\"object\":\"chat.completion.chunk\",\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],");
            try appendTokenIdsJson(a, &fb, sctx.token_ids.items);
            try fb.appendSlice(a, "}\n\ndata: [DONE]\n\n");
            sendBytes(cli, fb.items);
        } else {
            sendBytes(cli, "data: {\"id\":\"chatcmpl-inkling2\",\"object\":\"chat.completion.chunk\",\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
        }
    } else {
        const JsonCtx = struct {
            a: std.mem.Allocator,
            text: std.ArrayList(u8),
            capture_ids: bool = false,
            token_ids: std.ArrayList(u32) = .empty,
            fn onTok(raw: *anyopaque, token_id: u32, piece: []const u8) void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.capture_ids) c.token_ids.append(c.a, token_id) catch {};
                c.text.appendSlice(c.a, piece) catch {};
            }
        };
        var jctx = JsonCtx{ .a = a, .text = std.ArrayList(u8).empty, .capture_ids = req.return_token_ids };
        defer jctx.text.deinit(a);
        defer if (jctx.capture_ids) jctx.token_ids.deinit(a);
        const gs = inkling2_dflash2.generateInkling2Mtp(a, freq, eng, drafter, if (d_st.* != null) &d_st.*.? else null, ids.items, req.max_tokens, id_end, &jctx, JsonCtx.onTok, req.no_drafts) catch |err| {
            var eb: [512]u8 = undefined;
            const detail: []const u8 = if (err == error.HrxFailed)
                handleHrxFailure(npu_ctx, health, "serve-inkling2", &eb)
            else
                "";
            logf("[serve-inkling2] error: {s}\n", .{@errorName(err)});
            if (formatErrorJson(a, @errorName(err), detail)) |fe| {
                defer a.free(fe.body);
                sendHttpJson(a, cli, fe.http_status, fe.body);
            } else |_| {
                const cls = classifyEngineError(@errorName(err));
                sendHttpJson(a, cli, cls.http_status, "{\"error\":{\"message\":\"Generation error\",\"type\":\"server_error\"}}");
            }
            return;
        };
        health.recordSuccess();
        recordSpecStats(gs.prompt_tokens, gs.gen_tokens, gs.draft_steps, gs.drafted_total, gs.accepted_total, 0, @intFromFloat(gs.draft_ms * 1000.0), @intFromFloat(gs.verify_ms * 1000.0), 0, gs.drafted_total > 0);

        var resp = std.ArrayList(u8).empty;
        defer resp.deinit(a);
        try resp.appendSlice(a, "{\"id\":\"chatcmpl-inkling2\",\"object\":\"chat.completion\",\"model\":\"inkling-2-mini\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try appendJsonEscaped(a, &resp, jctx.text.items);
        var tail_b: [256]u8 = undefined;
        const ts = std.fmt.bufPrint(&tail_b, "}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}", .{
            gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + gs.gen_tokens,
        }) catch "}}]}";
        try resp.appendSlice(a, ts);
        if (req.return_token_ids) {
            if (resp.items.len > 0 and resp.items[resp.items.len - 1] == '}') resp.items.len -= 1;
            try resp.append(a, ',');
            try appendTokenIdsJson(a, &resp, jctx.token_ids.items);
            try resp.append(a, '}');
        }

        sendHttpJson(a, cli, "200 OK", resp.items);
    }
}

pub fn serveInkling2(
    a: std.mem.Allocator,
    npu_ctx: ?*hrx.Context,
    freq: i64,
    univ_b4_dir: []const u8,
    xdna_path: [*:0]const u8,
    dflash_path_opt: ?[*:0]const u8,
    host: []const u8,
    port: u16,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;

    const eng = try inkling2_npu.Inkling2Engine.initWithNpu(a, xdna_path, 2048, npu_ctx, univ_b4_dir);
    defer eng.deinit();
    var drafter: ?*inkling2_dflash2.Inkling2DFlash2 = null;
    var d_st: ?inkling2_dflash2.Inkling2DFlash2State = null;
    if (dflash_path_opt) |dp| {
        drafter = try inkling2_dflash2.Inkling2DFlash2.init(a, dp, eng);
        d_st = try inkling2_dflash2.Inkling2DFlash2State.init(a);
    }
    defer if (drafter) |d| d.deinit();
    defer if (d_st) |*s| s.deinit(a);

    var wsa: ws.WSAData = undefined;
    if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketFailed;
    defer _ = ws.closesocket(srv);

    const yes: c_int = 1;
    _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr = ws.SockAddrIn{
        .sin_family = ws.AF_INET,
        .sin_port = ws.htons(port),
        .sin_addr = parseIpv4(host),
    };
    if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (sockListen(srv, 16) != 0) return error.ListenFailed;

    logf("[trihelix] OpenAI server listening on http://{s}:{d} (model=inkling-2-mini, dflash2={}, npu={})\n", .{
        host, port, drafter != null, eng.npu != null,
    });

    var health = HealthTracker.initFromEnv();

    const id_sys = eng.tok.piece_to_id.get("<|message_system|>") orelse 0;
    const id_usr = eng.tok.piece_to_id.get("<|message_user|>") orelse 0;
    const id_mdl = eng.tok.piece_to_id.get("<|message_model|>") orelse 0;
    const id_txt = eng.tok.piece_to_id.get("<|content_text|>") orelse 0;
    const id_end = eng.tok.piece_to_id.get("<|end_message|>") orelse 0;

    while (true) {
        eng.pool.setIdle(true);
        const cli = sockAccept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        eng.pool.setIdle(false);
        handleInkling2Conn(a, npu_ctx, freq, eng, drafter, &d_st, &health, cli, id_sys, id_usr, id_mdl, id_txt, id_end) catch |err| {
            logf("[serve-inkling2] transient request error: {s}\n", .{@errorName(err)});
        };
    }
}

const DecisionEngine = union(enum) {
    kev: *kev_npu.KevEngine,
    clef: *clef_npu.ClefEngine,
    nemotron: *nemotron_npu.NemotronEngine,

    fn deinit(self: *@This()) void {
        switch (self.*) {
            .kev => |e| e.deinit(),
            .clef => |e| e.deinit(),
            .nemotron => |e| e.deinit(),
        }
    }
    fn setIdle(self: *@This(), idle: bool) void {
        switch (self.*) {
            .kev => |e| e.pool.setIdle(idle),
            .clef => |e| e.pool.setIdle(idle),
            .nemotron => |e| e.pool.setIdle(idle),
        }
    }
    fn modelId(self: @This()) []const u8 {
        return switch (self) {
            .kev => "kev-4b",
            .clef => "clef-flash",
            .nemotron => "nemotron-3.5-decision-8b",
        };
    }
    fn headTag(self: @This()) []const u8 {
        return switch (self) {
            .kev => |e| e.head_tag[0..e.head_tag_len],
            .clef => |e| e.head_tag[0..e.head_tag_len],
            .nemotron => |e| e.head_tag[0..e.head_tag_len],
        };
    }
    fn temperature(self: @This()) f32 {
        return switch (self) {
            .kev => |e| e.temperature,
            .clef => 1.0,
            .nemotron => 1.0,
        };
    }
    fn reloadHead(self: *@This(), path: [*:0]const u8) !void {
        switch (self.*) {
            .kev => |e| try e.reloadHead(path),
            .clef => |e| try e.reloadHead(path),
            .nemotron => |e| try e.reloadHead(path),
        }
    }
    fn evalJson(self: *@This(), alloc: std.mem.Allocator, body: []const u8) !struct { json: []u8, total_tokens: usize, cached_tokens: usize, elapsed_ms: f64, cache_hit: bool } {
        switch (self.*) {
            .kev => |e| {
                const r = try e.evaluateSystemOneJson(alloc, body, "kev-4b");
                return .{ .json = r.json, .total_tokens = r.total_tokens, .cached_tokens = r.cached_tokens, .elapsed_ms = r.elapsed_ms, .cache_hit = r.cache_hit };
            },
            .clef => |e| {
                const r = try e.evaluateSystemOneJson(alloc, body, "clef-flash");
                return .{ .json = r.json, .total_tokens = r.total_tokens, .cached_tokens = r.cached_tokens, .elapsed_ms = r.elapsed_ms, .cache_hit = r.cache_hit };
            },
            .nemotron => |e| {
                const r = try e.evalJson(alloc, body);
                return .{ .json = r.json, .total_tokens = r.total_tokens, .cached_tokens = 0, .elapsed_ms = r.elapsed_ms, .cache_hit = r.cache_hit };
            },
        }
    }
};

const DecisionShared = struct {
    a: std.mem.Allocator,
    ctx: ?*hrx.Context,
    eng: *DecisionEngine,
    is_clef: bool,
    head_override_path: ?[*:0]const u8,
    health: HealthTracker,
    req_num: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    in_flight: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    engine_lock: FutexMutex = .{},
    meta_lock: SpinLock = .{},
    head_tag_buf: [128]u8 = @splat(0),
    head_tag_len: usize = 0,
    temperature: f32 = 1.0,

    fn refreshMetaLocked(self: *DecisionShared) void {
        const tag = self.eng.headTag();
        const n = @min(tag.len, self.head_tag_buf.len);
        @memcpy(self.head_tag_buf[0..n], tag[0..n]);
        self.head_tag_len = n;
        self.temperature = self.eng.temperature();
    }
};

fn decisionConnThread(shared: *DecisionShared, cli: WinSocket) void {
    handleDecisionConn(shared, cli) catch |err| {
        logf("[serve-decision] transient request error: {s}\n", .{@errorName(err)});
    };
}

fn handleDecisionConn(
    shared: *DecisionShared,
    cli: WinSocket,
) !void {
    const a = shared.a;
    defer _ = ws.closesocket(cli);
    const nodelay: i32 = 1;
    _ = sockSetOpt(cli, ws.IPPROTO_TCP, ws.TCP_NODELAY, std.mem.asBytes(&nodelay).ptr, @sizeOf(i32));
    setSocketRecvTimeoutMs(cli, DEFAULT_RECV_TIMEOUT_MS);

    var req = readHttpRequest(a, cli) orelse return;
    defer req.deinit(a);
    const method = req.method;
    const path = req.path;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        _ = sendAll(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Private-Network: true\r\nConnection: close\r\n\r\n");
        return;
    }

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        var tag_copy: [128]u8 = undefined;
        var tag_len: usize = 0;
        var temp_val: f32 = 1.0;
        shared.meta_lock.lock();
        tag_len = shared.head_tag_len;
        @memcpy(tag_copy[0..tag_len], shared.head_tag_buf[0..tag_len]);
        temp_val = shared.temperature;
        shared.meta_lock.unlock();

        var hb: std.ArrayList(u8) = .empty;
        defer hb.deinit(a);
        try hb.appendSlice(a, "{\"status\":");
        try appendJsonEscaped(a, &hb, shared.health.statusLabel());
        try hb.appendSlice(a, ",\"engine\":\"trihelix\",\"version\":\"1.0.0\",\"model\":");
        try appendJsonEscaped(a, &hb, shared.eng.modelId());
        try hb.appendSlice(a, ",\"head\":");
        try appendJsonEscaped(a, &hb, tag_copy[0..tag_len]);
        var nbuf: [192]u8 = undefined;
        const nums = std.fmt.bufPrint(&nbuf, ",\"temperature\":{d:.6},\"requests_served\":{d},\"gpu_used_pct\":0", .{
            temp_val, shared.req_num.load(.acquire),
        }) catch unreachable;
        try hb.appendSlice(a, nums);
        try shared.health.appendTelemetryFields(a, &hb);
        try hb.append(a, '}');
        sendHttpJson(a, cli, shared.health.httpStatus(), hb.items);
        return;
    }

    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        var mb: [512]u8 = undefined;
        const ms = std.fmt.bufPrint(
            &mb,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"trihelix\":{{\"engine\":\"xdna2-npu\",\"capabilities\":[\"decision\",\"classification\"],\"recommended_role\":\"classifier\"}}}}]}}\n",
            .{shared.eng.modelId()},
        ) catch "{}";
        sendHttpJson(a, cli, "200 OK", ms);
        return;
    }

    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/reload-head")) {
        const reload_path = parseReloadHeadPath(a, req.body, shared.head_override_path) catch |err| {
            var ebuf: [256]u8 = undefined;
            const ej = std.fmt.bufPrint(&ebuf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\"}}}}\n", .{@errorName(err)}) catch "{\"error\":{\"message\":\"invalid reload-head request\",\"type\":\"invalid_request_error\"}}\n";
            sendHttpJson(a, cli, "400 Bad Request", ej);
            return;
        };
        defer a.free(reload_path);

        _ = shared.in_flight.fetchAdd(1, .acq_rel);
        shared.engine_lock.lock();
        shared.eng.setIdle(false);
        const reload_res = shared.eng.reloadHead(reload_path.ptr);
        if (reload_res) |_| {
            shared.meta_lock.lock();
            shared.refreshMetaLocked();
            shared.meta_lock.unlock();
        } else |_| {}
        if (shared.in_flight.fetchSub(1, .acq_rel) == 1) shared.eng.setIdle(true);
        shared.engine_lock.unlock();

        reload_res catch |err| {
            var ebuf: [256]u8 = undefined;
            const ej = std.fmt.bufPrint(&ebuf, "{{\"error\":{{\"message\":\"reload failed: {s}\",\"type\":\"invalid_request_error\"}}}}\n", .{@errorName(err)}) catch "{\"error\":{\"message\":\"reload failed\",\"type\":\"invalid_request_error\"}}\n";
            sendHttpJson(a, cli, "400 Bad Request", ej);
            return;
        };
        var ok_buf: std.ArrayList(u8) = .empty;
        defer ok_buf.deinit(a);
        try ok_buf.appendSlice(a, "{\"status\":\"reloaded\",\"model\":");
        try appendJsonEscaped(a, &ok_buf, shared.eng.modelId());
        try ok_buf.appendSlice(a, ",\"head\":");
        shared.meta_lock.lock();
        try appendJsonEscaped(a, &ok_buf, shared.head_tag_buf[0..shared.head_tag_len]);
        const temp_val = shared.temperature;
        shared.meta_lock.unlock();
        var tbuf: [64]u8 = undefined;
        const ts = std.fmt.bufPrint(&tbuf, ",\"temperature\":{d:.6}}}\n", .{temp_val}) catch unreachable;
        try ok_buf.appendSlice(a, ts);
        sendHttpJson(a, cli, "200 OK", ok_buf.items);
        return;
    }

    if (!std.mem.eql(u8, method, "POST") or (!std.mem.eql(u8, path, "/v1/systemone") and !std.mem.eql(u8, path, "/systemone"))) {
        sendHttpJson(a, cli, "404 Not Found", "{\"error\":{\"message\":\"This server is Decision Classifier only; use POST /v1/systemone\",\"type\":\"invalid_request_error\"}}\n");
        return;
    }

    const rnum = shared.req_num.fetchAdd(1, .acq_rel) + 1;
    _ = shared.in_flight.fetchAdd(1, .acq_rel);
    shared.engine_lock.lock();
    shared.eng.setIdle(false);
    const resp = shared.eng.evalJson(a, req.body) catch |err| {
        if (shared.in_flight.fetchSub(1, .acq_rel) == 1) shared.eng.setIdle(true);
        shared.engine_lock.unlock();
        const err_name = @errorName(err);
        const cls = classifyEngineError(err_name);
        var hrx_msg_buf: [512]u8 = undefined;
        var detail: []const u8 = "";
        if (cls.is_npu_error) {
            detail = handleHrxFailure(shared.ctx, &shared.health, shared.eng.modelId(), &hrx_msg_buf);
        } else if (std.mem.eql(u8, cls.http_status, "503 Service Unavailable")) {
            shared.health.recordHrxError(err_name);
        }
        logf("[{s}] req=#{d} POST {s} ERROR {s} ({s})\n", .{
            shared.eng.modelId(), rnum, path, err_name, cls.http_status,
        });
        if (formatErrorJson(a, err_name, detail)) |ef| {
            defer a.free(ef.body);
            sendHttpJson(a, cli, ef.http_status, ef.body);
        } else |_| {
            sendHttpJson(a, cli, cls.http_status, "{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\"}}");
        }
        return;
    };
    if (shared.in_flight.fetchSub(1, .acq_rel) == 1) shared.eng.setIdle(true);
    shared.engine_lock.unlock();
    defer a.free(resp.json);

    shared.health.recordSuccess();
    if (shared.is_clef) {
        logf("[{s}] req=#{d} POST {s} | {d} tok | {d:.1} ms | prefix_cache={s}({d}/{d}) | head={s}\n", .{
            shared.eng.modelId(), rnum, path, resp.total_tokens, resp.elapsed_ms,
            if (resp.cache_hit) "HIT" else "SYS", resp.cached_tokens, resp.total_tokens, shared.eng.headTag(),
        });
    } else {
        logf("[{s}] req=#{d} POST {s} | {d} tok | {d:.1} ms | prefix_cache={s} | head={s}\n", .{
            shared.eng.modelId(), rnum, path, resp.total_tokens, resp.elapsed_ms,
            if (resp.cache_hit) "HIT" else "MISS", shared.eng.headTag(),
        });
    }
    sendHttpJson(a, cli, "200 OK", resp.json);
}

/// Pure-Zig HTTP/1.1 Decision-Model Server (`trihelix serve-decision`) for `Kev-4B` (`kev_qwen35`) and `Clef-Flash` (`clef_qwen35`).
/// Auto-detects architecture from `.xdna` metadata and binds directly over WinSock2 or Linux POSIX sockets.
pub fn serveDecision(
    a: std.mem.Allocator,
    ctx: ?*hrx.Context,
    freq: i64,
    b16_dir: []const u8,
    xdna_path: [*:0]const u8,
    head_override_path: ?[*:0]const u8,
    host_str: []const u8,
    port: u16,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;

    var is_clef = false;
    var is_nemotron = false;
    {
        var xf_probe = try xdna_fmt.XdnaFile.openMmap(a, xdna_path);
        defer xf_probe.close();
        if (xf_probe.getStr("arch")) |arch| {
            if (std.mem.eql(u8, arch, "clef_qwen35")) is_clef = true;
            if (std.mem.eql(u8, arch, "nemotron_decision")) is_nemotron = true;
        }
    }

    var eng: DecisionEngine = if (is_clef)
        .{ .clef = try clef_npu.ClefEngine.init(a, ctx, freq, b16_dir, xdna_path, head_override_path) }
    else if (is_nemotron)
        .{ .nemotron = try nemotron_npu.NemotronEngine.init(a, ctx, freq, b16_dir, xdna_path) }
    else
        .{ .kev = try kev_npu.KevEngine.init(a, ctx, freq, b16_dir, xdna_path, head_override_path) };
    defer eng.deinit();

    var winsock_ok = false;
    if (comptime hrx.is_windows) {
        var wsa: ws.WSAData = undefined;
        if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
        winsock_ok = true;
    }
    defer if (winsock_ok) {
        if (comptime hrx.is_windows) _ = ws.WSACleanup();
    };

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketCreateFailed;
    defer _ = ws.closesocket(srv);

    const one: i32 = 1;
    _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, std.mem.asBytes(&one).ptr, @sizeOf(i32));

    var addr = ws.SockAddrIn{
        .sin_family = ws.AF_INET,
        .sin_port = ws.htons(port),
        .sin_addr = parseIpv4(host_str),
    };
    if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (sockListen(srv, 64) != 0) return error.ListenFailed;

    logf(
        "[trihelix-http] Decision Server READY on http://{s}:{d} ({s} | head={s} | T={d:.5} | npu={})\n",
        .{ host_str, port, eng.modelId(), eng.headTag(), eng.temperature(), ctx != null },
    );

    var shared = DecisionShared{
        .a = a,
        .ctx = ctx,
        .eng = &eng,
        .is_clef = is_clef,
        .head_override_path = head_override_path,
        .health = HealthTracker.initFromEnv(),
    };
    shared.refreshMetaLocked();
    eng.setIdle(true);
    while (true) {
        const cli = sockAccept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        if (std.Thread.spawn(.{}, decisionConnThread, .{ &shared, cli })) |th| {
            th.detach();
        } else |_| {
            decisionConnThread(&shared, cli);
        }
    }
}

fn handleHyMtConn(
    a: std.mem.Allocator,
    ctx_opt: ?*hrx.Context,
    freq: i64,
    eng: *hymt_npu.HyMtEngine,
    health: *HealthTracker,
    req_counter: *u64,
    cli: WinSocket,
) !void {
    defer _ = ws.closesocket(cli);
    const yes: c_int = 1;
    _ = sockSetOpt(cli, ws.IPPROTO_TCP, ws.TCP_NODELAY, @ptrCast(&yes), @sizeOf(c_int));
    setSocketRecvTimeoutMs(cli, DEFAULT_RECV_TIMEOUT_MS);

    var req_http = readHttpRequest(a, cli) orelse return;
    defer req_http.deinit(a);
    const method = req_http.method;
    const path = req_http.path;
    const body = req_http.body;

    const sendBytes = struct {
        fn f(s: ws.SOCKET, data: []const u8) void {
            _ = sendAll(s, data);
        }
    }.f;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        sendBytes(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Private-Network: true\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var hb: [256]u8 = undefined;
        const head = std.fmt.bufPrint(&hb, "{{\"status\":\"{s}\",\"engine\":\"trihelix\",\"version\":\"1.0.0\",\"model\":\"hy-mt3-1.8b\",\"npu\":{},\"b16\":{},\"ctx\":{d},\"gpu_used_pct\":0", .{
            health.statusLabel(), eng.npu != null, eng.mexe_b16 != null, eng.max_ctx,
        }) catch "{";
        try out.appendSlice(a, head);
        try health.appendTelemetryFields(a, &out);
        try out.append(a, '}');
        var hdr_b: [320]u8 = undefined;
        const hh = std.fmt.bufPrint(&hdr_b, "HTTP/1.1 {s}\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{
            health.httpStatus(), out.items.len,
        }) catch "";
        sendBytes(cli, hh);
        sendBytes(cli, out.items);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        var mb_buf: [512]u8 = undefined;
        const ms = std.fmt.bufPrint(
            &mb_buf,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"hy-mt3-1.8b\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"context_window\":{d},\"trihelix\":{{\"engine\":\"xdna2-npu\",\"capabilities\":[\"chat\",\"streaming\",\"translation\"],\"recommended_role\":\"translator\"}}}}]}}",
            .{eng.max_ctx},
        ) catch "{}";
        var hdr_b: [320]u8 = undefined;
        const hh = std.fmt.bufPrint(&hdr_b, "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ms.len}) catch "";
        sendBytes(cli, hh);
        sendBytes(cli, ms);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/stats")) {
        sendStatsJson(a, cli);
        return;
    }
    if (!std.mem.eql(u8, method, "POST") or (!std.mem.eql(u8, path, "/v1/chat/completions") and !std.mem.eql(u8, path, "/chat/completions"))) {
        sendBytes(cli, "HTTP/1.1 404 Not Found\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    var req = parseOpenAiRequest(a, body) catch {
        sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON or missing messages array\",\"type\":\"invalid_request_error\"}}");
        return;
    };
    defer req.deinit(a);

    req_counter.* += 1;
    const chat_msgs = try a.alloc(tok_mod.Tokenizer.ChatMessage, req.messages.len);
    defer a.free(chat_msgs);
    for (req.messages, 0..) |m, mi| chat_msgs[mi] = .{ .role = m.role, .content = m.content };
    const prompt_ids = eng.tok.encodeHunyuanMessages(chat_msgs) catch {
        sendBytes(cli, "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    defer a.free(prompt_ids);

    const max_toks: usize = @min(req.max_tokens, if (eng.max_ctx > prompt_ids.len) eng.max_ctx - prompt_ids.len else 1);
    const samp = sampling.SamplingParams{
        .temperature = req.temperature orelse 0.0,
        .top_p = req.top_p orelse 0.8,
        .repeat_penalty = req.repeat_penalty orelse 1.05,
    };

    if (req.stream) {
        sendBytes(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nConnection: close\r\n\r\n");
        const SseCtx = struct {
            a: std.mem.Allocator,
            s: ws.SOCKET,
            pending: std.ArrayList(u8),
            capture_ids: bool = false,
            token_ids: std.ArrayList(u32) = .empty,
            fn flushChunk(c: *@This(), text: []const u8) bool {
                if (text.len == 0) return true;
                var jbuf = std.ArrayList(u8).empty;
                defer jbuf.deinit(c.a);
                jbuf.appendSlice(c.a, "data: {\"id\":\"chatcmpl-hymt\",\"object\":\"chat.completion.chunk\",\"model\":\"hy-mt3-1.8b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":") catch return false;
                appendJsonEscaped(c.a, &jbuf, text) catch return false;
                jbuf.appendSlice(c.a, "},\"finish_reason\":null}]}\n\n") catch return false;
                return sendAll(c.s, jbuf.items);
            }
            fn onTok(raw: *anyopaque, token_id: u32, piece: []const u8) bool {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.capture_ids) c.token_ids.append(c.a, token_id) catch return false;
                if (isSocketClosed(c.s)) return false;
                c.pending.appendSlice(c.a, piece) catch return false;
                const clen = completeUtf8PrefixLen(c.pending.items);
                if (clen == 0) return true;
                const ok = c.flushChunk(c.pending.items[0..clen]);
                if (clen < c.pending.items.len) {
                    const rem = c.pending.items.len - clen;
                    std.mem.copyForwards(u8, c.pending.items[0..rem], c.pending.items[clen..]);
                    c.pending.items.len = rem;
                } else {
                    c.pending.clearRetainingCapacity();
                }
                return ok;
            }
        };
        var sctx = SseCtx{ .a = a, .s = cli, .pending = .empty, .capture_ids = req.return_token_ids };
        defer sctx.pending.deinit(a);
        defer if (sctx.capture_ids) sctx.token_ids.deinit(a);
        const gs = eng.generate(freq, prompt_ids, max_toks, samp, &sctx, SseCtx.onTok) catch |err| {
            if (err == error.HrxFailed) {
                var eb: [512]u8 = undefined;
                _ = handleHrxFailure(ctx_opt, health, "serve-hymt", &eb);
            }
            logf("[serve-hymt] req=#{d} error: {s}\n", .{ req_counter.*, @errorName(err) });
            return;
        };
        health.recordSuccess();
        recordSpecStats(gs.prompt_tokens, gs.gen_tokens, 0, 0, 0, 0, 0, 0, 0, false);
        if (!gs.cancelled) {
            if (sctx.pending.items.len > 0) _ = sctx.flushChunk(sctx.pending.items);
            if (req.return_token_ids) {
                var fb: std.ArrayList(u8) = .empty;
                defer fb.deinit(a);
                try fb.appendSlice(a, "data: {\"id\":\"chatcmpl-hymt\",\"object\":\"chat.completion.chunk\",\"model\":\"hy-mt3-1.8b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],");
                try appendTokenIdsJson(a, &fb, sctx.token_ids.items);
                try fb.appendSlice(a, "}\n\ndata: [DONE]\n\n");
                sendBytes(cli, fb.items);
            } else {
                sendBytes(cli, "data: {\"id\":\"chatcmpl-hymt\",\"object\":\"chat.completion.chunk\",\"model\":\"hy-mt3-1.8b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n");
            }
        }
        const tps = if (gs.decode_ms > 0) @as(f64, @floatFromInt(gs.gen_tokens)) / (gs.decode_ms / 1000.0) else 0.0;
        logf("[serve-hymt] 200 POST /v1/chat/completions stream=true | prompt={d} (cached={d}) | gen={d} tok | pf={d:.0}ms | {d:.1} tok/s{s}\n", .{
            gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens, gs.prefill_ms, tps, if (gs.cancelled) " [cancelled]" else "",
        });
    } else {
        const JsonCtx = struct {
            a: std.mem.Allocator,
            s: ws.SOCKET,
            text: std.ArrayList(u8),
            capture_ids: bool = false,
            token_ids: std.ArrayList(u32) = .empty,
            fn onTok(raw: *anyopaque, token_id: u32, piece: []const u8) bool {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.capture_ids) c.token_ids.append(c.a, token_id) catch return false;
                if (isSocketClosed(c.s)) return false;
                c.text.appendSlice(c.a, piece) catch return false;
                return true;
            }
        };
        var jctx = JsonCtx{ .a = a, .s = cli, .text = .empty, .capture_ids = req.return_token_ids };
        defer jctx.text.deinit(a);
        defer if (jctx.capture_ids) jctx.token_ids.deinit(a);
        const gs = eng.generate(freq, prompt_ids, max_toks, samp, &jctx, JsonCtx.onTok) catch |err| {
            var eb: [512]u8 = undefined;
            const detail: []const u8 = if (err == error.HrxFailed)
                handleHrxFailure(ctx_opt, health, "serve-hymt", &eb)
            else
                "";
            logf("[serve-hymt] req=#{d} error: {s}\n", .{ req_counter.*, @errorName(err) });
            if (formatErrorJson(a, @errorName(err), detail)) |fe| {
                defer a.free(fe.body);
                sendHttpJson(a, cli, fe.http_status, fe.body);
            } else |_| {
                const cls = classifyEngineError(@errorName(err));
                sendHttpJson(a, cli, cls.http_status, "{\"error\":{\"message\":\"Generation error\",\"type\":\"server_error\"}}");
            }
            return;
        };
        health.recordSuccess();
        recordSpecStats(gs.prompt_tokens, gs.gen_tokens, 0, 0, 0, 0, 0, 0, 0, false);
        if (gs.cancelled) return;
        const tps = if (gs.decode_ms > 0) @as(f64, @floatFromInt(gs.gen_tokens)) / (gs.decode_ms / 1000.0) else 0.0;

        var resp = std.ArrayList(u8).empty;
        defer resp.deinit(a);
        try resp.appendSlice(a, "{\"id\":\"chatcmpl-hymt\",\"object\":\"chat.completion\",\"model\":\"hy-mt3-1.8b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try appendJsonEscaped(a, &resp, jctx.text.items);
        var tail_b: [320]u8 = undefined;
        const ts = std.fmt.bufPrint(&tail_b, "}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.1},\"predicted_ms\":{d:.1},\"predicted_per_second\":{d:.2},\"cached_tokens\":{d}}}}}", .{
            gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + gs.gen_tokens, gs.prefill_ms, gs.decode_ms, tps, gs.cached_tokens,
        }) catch "}}]}";
        try resp.appendSlice(a, ts);
        if (req.return_token_ids) {
            if (resp.items.len > 0 and resp.items[resp.items.len - 1] == '}') resp.items.len -= 1;
            try resp.append(a, ',');
            try appendTokenIdsJson(a, &resp, jctx.token_ids.items);
            try resp.append(a, '}');
        }

        var hdr_b: [320]u8 = undefined;
        const hh = std.fmt.bufPrint(&hdr_b, "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{resp.items.len}) catch "";
        sendBytes(cli, hh);
        sendBytes(cli, resp.items);
        logf("[serve-hymt] 200 POST /v1/chat/completions stream=false | prompt={d} (cached={d}) | gen={d} tok | pf={d:.0}ms | {d:.1} tok/s\n", .{
            gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens, gs.prefill_ms, tps,
        });
    }
}

/// Serve `hunyuan-dense` (Tencent Hy-MT3-1.8B / Hy-MT2-1.8B) as an OpenAI-compatible HTTP/1.1 + SSE server
/// on AMD XDNA 2 NPU (`univ_b4_dir`) or Zen 5 CPU (`univ_b4_dir = "cpu"`).
pub fn serveHyMt(
    a: std.mem.Allocator,
    ctx_opt: ?*hrx.Context,
    freq: i64,
    univ_b4_dir: []const u8,
    xdna_path: [*:0]const u8,
    host: []const u8,
    port: u16,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;

    const eng = try hymt_npu.HyMtEngine.init(a, ctx_opt, freq, univ_b4_dir, xdna_path);
    defer eng.deinit();

    var wsa: ws.WSAData = undefined;
    if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketFailed;
    defer _ = ws.closesocket(srv);

    const yes: c_int = 1;
    _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr = ws.SockAddrIn{
        .sin_family = @intCast(ws.AF_INET),
        .sin_port = ws.htons(port),
        .sin_addr = parseIpv4(host),
    };
    if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (sockListen(srv, 32) != 0) return error.ListenFailed;

    logf("[trihelix] OpenAI server listening on http://{s}:{d} (model=hy-mt3-1.8b, npu={}, b16={}, ctx={d})\n", .{
        host, port, eng.npu != null, eng.mexe_b16 != null, eng.max_ctx,
    });

    var req_counter: u64 = 0;
    var health = HealthTracker.initFromEnv();
    while (true) {
        eng.pool.setIdle(true);
        const cli = sockAccept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        eng.pool.setIdle(false);
        handleHyMtConn(a, ctx_opt, freq, eng, &health, &req_counter, cli) catch |err| {
            logf("[serve-hymt] transient request error: {s}\n", .{@errorName(err)});
        };
    }
}

fn handleLfm3Conn(
    a: std.mem.Allocator,
    ctx_opt: ?*hrx.Context,
    eng: *lfm3_npu.Lfm3Engine,
    df_opt: ?*lfm3_npu.Lfm3DFlash2,
    ds_opt: ?*lfm3_npu.Lfm3DFlash2State,
    health: *HealthTracker,
    req_counter: *u64,
    cli: WinSocket,
) !void {
    defer _ = ws.closesocket(cli);
    const yes: c_int = 1;
    _ = sockSetOpt(cli, ws.IPPROTO_TCP, ws.TCP_NODELAY, @ptrCast(&yes), @sizeOf(c_int));
    setSocketRecvTimeoutMs(cli, DEFAULT_RECV_TIMEOUT_MS);

    var req_http = readHttpRequest(a, cli) orelse return;
    defer req_http.deinit(a);
    const method = req_http.method;
    const path = req_http.path;
    const body = req_http.body;

    const sendBytes = struct {
        fn f(s: ws.SOCKET, data: []const u8) void {
            _ = sendAll(s, data);
        }
    }.f;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        sendBytes(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Private-Network: true\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        var hb: [256]u8 = undefined;
        const head = std.fmt.bufPrint(&hb, "{{\"status\":\"{s}\",\"engine\":\"trihelix\",\"version\":\"1.0.0\",\"model\":\"lfm3-1.7b\",\"npu\":{},\"b16\":{},\"dflash2\":{},\"ctx\":{d},\"gpu_used_pct\":0", .{
            health.statusLabel(), eng.npu != null, eng.mexe_b16 != null, df_opt != null, eng.max_ctx,
        }) catch "{";
        try out.appendSlice(a, head);
        try health.appendTelemetryFields(a, &out);
        try out.append(a, '}');
        var hdr_b: [320]u8 = undefined;
        const hh = std.fmt.bufPrint(&hdr_b, "HTTP/1.1 {s}\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{
            health.httpStatus(), out.items.len,
        }) catch "";
        sendBytes(cli, hh);
        sendBytes(cli, out.items);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        var mb_buf: [512]u8 = undefined;
        const ms = std.fmt.bufPrint(
            &mb_buf,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"lfm3-1.7b\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"context_window\":{d},\"trihelix\":{{\"engine\":\"xdna2-npu\",\"capabilities\":[\"chat\",\"streaming\",\"speculative-dflash2\"],\"recommended_role\":\"fast-edge-chat\"}}}}]}}",
            .{eng.max_ctx},
        ) catch "{}";
        var hdr_b: [320]u8 = undefined;
        const hh = std.fmt.bufPrint(&hdr_b, "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ms.len}) catch "";
        sendBytes(cli, hh);
        sendBytes(cli, ms);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/stats")) {
        sendStatsJson(a, cli);
        return;
    }
    if (!std.mem.eql(u8, method, "POST") or (!std.mem.eql(u8, path, "/v1/chat/completions") and !std.mem.eql(u8, path, "/chat/completions"))) {
        sendBytes(cli, "HTTP/1.1 404 Not Found\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    var req = parseOpenAiRequest(a, body) catch {
        sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON or missing messages array\",\"type\":\"invalid_request_error\"}}");
        return;
    };
    defer req.deinit(a);

    req_counter.* += 1;
    const chat_msgs = try a.alloc(tok_mod.Tokenizer.ChatMessage, req.messages.len);
    defer a.free(chat_msgs);
    for (req.messages, 0..) |m, mi| chat_msgs[mi] = .{ .role = m.role, .content = m.content };
    const prompt_ids = eng.tok.encodeLfm3Messages(chat_msgs, false) catch {
        sendBytes(cli, "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    };
    defer a.free(prompt_ids);

    if (prompt_ids.len >= eng.max_ctx) {
        var eb: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(
            &eb,
            "{{\"error\":{{\"message\":\"Prompt length ({d} tokens) exceeds context window ({d} tokens).\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}}}",
            .{ prompt_ids.len, eng.max_ctx },
        ) catch "{\"error\":{\"message\":\"Prompt exceeds context window\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";
        sendHttpJson(a, cli, "400 Bad Request", msg);
        return;
    }

    const max_toks: usize = @min(req.max_tokens, eng.max_ctx - prompt_ids.len);
    const samp = sampling.SamplingParams{
        .temperature = req.temperature orelse 0.0,
        .top_p = req.top_p orelse 0.8,
        .repeat_penalty = req.repeat_penalty orelse 1.0,
    };
    var max_stop_len: usize = 0;
    for (req.stop_seqs) |st| max_stop_len = @max(max_stop_len, st.len);
    const stop_guard: usize = if (max_stop_len > 1) max_stop_len - 1 else 0;

    if (req.stream) {
        sendBytes(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nConnection: close\r\n\r\n");
        const SseCtx = struct {
            a: std.mem.Allocator,
            s: ws.SOCKET,
            pending: std.ArrayList(u8),
            full_text: std.ArrayList(u8),
            stop_seqs: []const []const u8,
            stop_guard: usize,
            stopped_by_seq: bool = false,
            capture_ids: bool = false,
            token_ids: std.ArrayList(u32) = .empty,
            fn flushChunk(c: *@This(), text: []const u8) bool {
                if (text.len == 0) return true;
                var jbuf = std.ArrayList(u8).empty;
                defer jbuf.deinit(c.a);
                jbuf.appendSlice(c.a, "data: {\"id\":\"chatcmpl-lfm3\",\"object\":\"chat.completion.chunk\",\"model\":\"lfm3-1.7b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":") catch return false;
                appendJsonEscaped(c.a, &jbuf, text) catch return false;
                jbuf.appendSlice(c.a, "},\"finish_reason\":null}]}\n\n") catch return false;
                return sendAll(c.s, jbuf.items);
            }
            fn onTok(raw: *anyopaque, token_id: u32, piece: []const u8) bool {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.capture_ids) c.token_ids.append(c.a, token_id) catch return false;
                if (isSocketClosed(c.s)) return false;
                c.full_text.appendSlice(c.a, piece) catch return false;
                c.pending.appendSlice(c.a, piece) catch return false;
                if (cascade3MatchStopSeq(c.full_text.items, c.stop_seqs)) |matched_st| {
                    const matched_stop = matched_st.len;
                    if (matched_stop <= c.pending.items.len) {
                        c.pending.items.len -= matched_stop;
                    } else {
                        c.pending.clearRetainingCapacity();
                    }
                    c.stopped_by_seq = true;
                    return false;
                }
                const hold = partialMatchTailLen(c.pending.items, c.stop_seqs);
                if (c.pending.items.len <= hold) return true;
                const safe_len = c.pending.items.len - hold;
                const clen = completeUtf8PrefixLen(c.pending.items[0..safe_len]);
                if (clen == 0) return true;
                const ok = c.flushChunk(c.pending.items[0..clen]);
                if (clen < c.pending.items.len) {
                    const rem = c.pending.items.len - clen;
                    std.mem.copyForwards(u8, c.pending.items[0..rem], c.pending.items[clen..]);
                    c.pending.items.len = rem;
                } else {
                    c.pending.clearRetainingCapacity();
                }
                return ok;
            }
        };
        var sctx = SseCtx{
            .a = a,
            .s = cli,
            .pending = .empty,
            .full_text = .empty,
            .stop_seqs = req.stop_seqs,
            .stop_guard = stop_guard,
            .capture_ids = req.return_token_ids,
        };
        defer sctx.pending.deinit(a);
        defer sctx.full_text.deinit(a);
        defer if (sctx.capture_ids) sctx.token_ids.deinit(a);
        const gs = eng.generate(prompt_ids, max_toks, samp, df_opt, ds_opt, &sctx, SseCtx.onTok) catch |err| {
            if (err == error.HrxFailed) {
                var eb: [512]u8 = undefined;
                _ = handleHrxFailure(ctx_opt, health, "serve-lfm3", &eb);
            }
            logf("[serve-lfm3] req=#{d} error: {s}\n", .{ req_counter.*, @errorName(err) });
            return;
        };
        health.recordSuccess();
        recordSpecStats(
            gs.prompt_tokens,
            gs.gen_tokens,
            gs.dflash_rounds,
            gs.dflash_drafted,
            gs.dflash_accepted,
            0,
            @intFromFloat(@max(0.0, gs.draft_ms * 1000.0)),
            @intFromFloat(@max(0.0, gs.verify_ms * 1000.0)),
            0,
            df_opt != null,
        );
        if (!gs.cancelled or sctx.stopped_by_seq) {
            if (sctx.pending.items.len > 0) _ = sctx.flushChunk(sctx.pending.items);
            const finish_reason: []const u8 = if (!sctx.stopped_by_seq and gs.gen_tokens >= max_toks) "length" else "stop";
            var fb: std.ArrayList(u8) = .empty;
            defer fb.deinit(a);
            var fin_b: [256]u8 = undefined;
            const fin = std.fmt.bufPrint(&fin_b, "data: {{\"id\":\"chatcmpl-lfm3\",\"object\":\"chat.completion.chunk\",\"model\":\"lfm3-1.7b\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}", .{finish_reason}) catch "";
            try fb.appendSlice(a, fin);
            if (req.return_token_ids) {
                if (fb.items.len > 0 and fb.items[fb.items.len - 1] == '}') fb.items.len -= 1;
                try fb.append(a, ',');
                try appendTokenIdsJson(a, &fb, sctx.token_ids.items);
                try fb.append(a, '}');
            }
            try fb.appendSlice(a, "\n\ndata: [DONE]\n\n");
            sendBytes(cli, fb.items);
        }
        const tps = if (gs.decode_ms > 0) @as(f64, @floatFromInt(gs.gen_tokens)) / (gs.decode_ms / 1000.0) else 0.0;
        logf("[serve-lfm3] 200 POST /v1/chat/completions stream=true | prompt={d} (cached={d}) | gen={d} tok | pf={d:.0}ms | {d:.1} tok/s{s}\n", .{
            gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens, gs.prefill_ms, tps, if (gs.cancelled and !sctx.stopped_by_seq) " [cancelled]" else "",
        });
    } else {
        const JsonCtx = struct {
            a: std.mem.Allocator,
            s: ws.SOCKET,
            text: std.ArrayList(u8),
            stop_seqs: []const []const u8,
            stopped_by_seq: bool = false,
            capture_ids: bool = false,
            token_ids: std.ArrayList(u32) = .empty,
            fn onTok(raw: *anyopaque, token_id: u32, piece: []const u8) bool {
                const c: *@This() = @ptrCast(@alignCast(raw));
                if (c.capture_ids) c.token_ids.append(c.a, token_id) catch return false;
                if (isSocketClosed(c.s)) return false;
                c.text.appendSlice(c.a, piece) catch return false;
                if (cascade3MatchStopSeq(c.text.items, c.stop_seqs)) |matched_st| {
                    c.text.items.len -= matched_st.len;
                    c.stopped_by_seq = true;
                    return false;
                }
                return true;
            }
        };
        var jctx = JsonCtx{
            .a = a,
            .s = cli,
            .text = .empty,
            .stop_seqs = req.stop_seqs,
            .capture_ids = req.return_token_ids,
        };
        defer jctx.text.deinit(a);
        defer if (jctx.capture_ids) jctx.token_ids.deinit(a);
        const gs = eng.generate(prompt_ids, max_toks, samp, df_opt, ds_opt, &jctx, JsonCtx.onTok) catch |err| {
            var eb: [512]u8 = undefined;
            const detail: []const u8 = if (err == error.HrxFailed)
                handleHrxFailure(ctx_opt, health, "serve-lfm3", &eb)
            else
                "";
            logf("[serve-lfm3] req=#{d} error: {s}\n", .{ req_counter.*, @errorName(err) });
            if (formatErrorJson(a, @errorName(err), detail)) |fe| {
                defer a.free(fe.body);
                sendHttpJson(a, cli, fe.http_status, fe.body);
            } else |_| {
                const cls = classifyEngineError(@errorName(err));
                sendHttpJson(a, cli, cls.http_status, "{\"error\":{\"message\":\"Generation error\",\"type\":\"server_error\"}}");
            }
            return;
        };
        health.recordSuccess();
        recordSpecStats(
            gs.prompt_tokens,
            gs.gen_tokens,
            gs.dflash_rounds,
            gs.dflash_drafted,
            gs.dflash_accepted,
            0,
            @intFromFloat(@max(0.0, gs.draft_ms * 1000.0)),
            @intFromFloat(@max(0.0, gs.verify_ms * 1000.0)),
            0,
            df_opt != null,
        );
        if (gs.cancelled and !jctx.stopped_by_seq) return;
        const tps = if (gs.decode_ms > 0) @as(f64, @floatFromInt(gs.gen_tokens)) / (gs.decode_ms / 1000.0) else 0.0;
        const finish_reason: []const u8 = if (!jctx.stopped_by_seq and gs.gen_tokens >= max_toks) "length" else "stop";

        var resp = std.ArrayList(u8).empty;
        defer resp.deinit(a);
        try resp.appendSlice(a, "{\"id\":\"chatcmpl-lfm3\",\"object\":\"chat.completion\",\"model\":\"lfm3-1.7b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        try appendJsonEscaped(a, &resp, jctx.text.items);
        var tail_b: [448]u8 = undefined;
        const ts = std.fmt.bufPrint(&tail_b, "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"prompt_ms\":{d:.1},\"predicted_ms\":{d:.1},\"predicted_per_second\":{d:.2},\"cached_tokens\":{d},\"dflash_rounds\":{d},\"dflash_accepted\":{d}}}}}", .{
            finish_reason, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + gs.gen_tokens, gs.cached_tokens, gs.prefill_ms, gs.decode_ms, tps, gs.cached_tokens, gs.dflash_rounds, gs.dflash_accepted,
        }) catch "}}]}";
        try resp.appendSlice(a, ts);
        if (req.return_token_ids) {
            if (resp.items.len > 0 and resp.items[resp.items.len - 1] == '}') resp.items.len -= 1;
            try resp.append(a, ',');
            try appendTokenIdsJson(a, &resp, jctx.token_ids.items);
            try resp.append(a, '}');
        }

        var hdr_b: [320]u8 = undefined;
        const hh = std.fmt.bufPrint(&hdr_b, "HTTP/1.1 200 OK\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{resp.items.len}) catch "";
        sendBytes(cli, hh);
        sendBytes(cli, resp.items);
        logf("[serve-lfm3] 200 POST /v1/chat/completions stream=false | prompt={d} (cached={d}) | gen={d} tok | pf={d:.0}ms | {d:.1} tok/s\n", .{
            gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens, gs.prefill_ms, tps,
        });
    }
}

/// Serve `LiquidAI/LFM3-1.7B` (+ optional `LFM3-1.7B-DFlash2` drafter) as an OpenAI-compatible HTTP/1.1 + SSE server
/// on AMD XDNA 2 NPU (`univ_dir`) or Zen 5 CPU (`univ_dir == null` / `"cpu"`).
pub fn serveLfm3(
    a: std.mem.Allocator,
    ctx_opt: ?*hrx.Context,
    freq: i64,
    univ_dir: ?[]const u8,
    xdna_path: [*:0]const u8,
    dflash_path: ?[*:0]const u8,
    host: []const u8,
    port: u16,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;

    const eng = try lfm3_npu.Lfm3Engine.init(a, ctx_opt, freq, univ_dir, xdna_path);
    defer eng.deinit();

    var df: ?*lfm3_npu.Lfm3DFlash2 = null;
    var ds: ?lfm3_npu.Lfm3DFlash2State = null;
    if (dflash_path) |dp| {
        df = try lfm3_npu.Lfm3DFlash2.load(a, eng, dp);
        ds = try lfm3_npu.Lfm3DFlash2State.init(a);
    }
    defer if (ds) |*s| s.deinit();
    defer if (df) |d| d.deinit();

    var wsa: ws.WSAData = undefined;
    if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketFailed;
    defer _ = ws.closesocket(srv);

    const yes: c_int = 1;
    _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr = ws.SockAddrIn{
        .sin_family = @intCast(ws.AF_INET),
        .sin_port = ws.htons(port),
        .sin_addr = parseIpv4(host),
    };
    if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (sockListen(srv, 32) != 0) return error.ListenFailed;

    logf("[trihelix] OpenAI server listening on http://{s}:{d} (model=lfm3-1.7b, npu={}, b16={}, dflash2={}, ctx={d})\n", .{
        host, port, eng.npu != null, eng.mexe_b16 != null, df != null, eng.max_ctx,
    });

    var req_counter: u64 = 0;
    var health = HealthTracker.initFromEnv();
    while (true) {
        eng.pool.setIdle(true);
        const cli = sockAccept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        eng.pool.setIdle(false);
        handleLfm3Conn(a, ctx_opt, eng, df, if (ds) |*s| s else null, &health, &req_counter, cli) catch |err| {
            logf("[serve-lfm3] transient request error: {s}\n", .{@errorName(err)});
        };
    }
}

test "splitThinking separates reasoning_content from answer cleanly" {
    const s = splitThinking("<think>\nStep 1: check files.\n</think>\n\nDone!");
    try std.testing.expectEqualStrings("Step 1: check files.", s.reasoning);
    try std.testing.expectEqualStrings("Done!", s.rest);
    const s_implicit = splitThinking("Step 1: implicit open.\n</think>\nFinal answer");
    try std.testing.expectEqualStrings("Step 1: implicit open.", s_implicit.reasoning);
    try std.testing.expectEqualStrings("Final answer", s_implicit.rest);
    const s2 = splitThinking("Plain answer");
    try std.testing.expectEqualStrings("", s2.reasoning);
    try std.testing.expectEqualStrings("Plain answer", s2.rest);
}

test "completeUtf8PrefixLen holds incomplete trailing multi-byte UTF-8 sequences" {
    try std.testing.expectEqual(@as(usize, 3), completeUtf8PrefixLen("abc"));
    // "O(2" followed by first byte of U+00B2 ('²' = 0xC2 0xB2)
    try std.testing.expectEqual(@as(usize, 3), completeUtf8PrefixLen(&.{ 'O', '(', '2', 0xC2 }));
    // Complete "O(2²)"
    try std.testing.expectEqual(@as(usize, 6), completeUtf8PrefixLen(&.{ 'O', '(', '2', 0xC2, 0xB2, ')' }));
    // Incomplete 3-byte char (e.g. '—' = 0xE2 0x80 0x94)
    try std.testing.expectEqual(@as(usize, 1), completeUtf8PrefixLen(&.{ 'a', 0xE2, 0x80 }));
    try std.testing.expectEqual(@as(usize, 4), completeUtf8PrefixLen(&.{ 'a', 0xE2, 0x80, 0x94 }));
}

test "appendJsonEscaped escapes special characters cleanly" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try appendJsonEscaped(a, &out, "hi \"world\"\n\\tab\t!");
    try std.testing.expectEqualStrings("\"hi \\\"world\\\"\\n\\\\tab\\t!\"", out.items);
}

test "parseToolCalls extracts Qwen4 XML function/parameter tool_call blocks" {
    const a = std.testing.allocator;
    const raw = "<tool_call>\n<function=get_weather>\n<parameter=city>\nHelsinki\n</parameter>\n<parameter=units>\nmetric\n</parameter>\n</function>\n</tool_call>";
    var pc = try parseToolCalls(a, raw);
    defer pc.deinit(a);
    try std.testing.expectEqualStrings("", pc.clean_text);
    try std.testing.expectEqual(@as(usize, 1), pc.tool_calls.len);
    try std.testing.expectEqualStrings("get_weather", pc.tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Helsinki\",\"units\":\"metric\"}", pc.tool_calls[0].arguments);
}

test "parseToolCalls extracts Qwen tool_call blocks cleanly" {
    const a = std.testing.allocator;
    const raw = "Let me check.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"README.md\"}}\n</tool_call>\n";
    var res = try parseToolCalls(a, raw);
    defer res.deinit(a);
    try std.testing.expectEqualStrings("Let me check.", res.clean_text);
    try std.testing.expectEqual(@as(usize, 1), res.tool_calls.len);
    try std.testing.expectEqualStrings("read_file", res.tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"path\":\"README.md\"}", res.tool_calls[0].arguments);
}

test "parseOpenAiRequest handles multi-part content, tools, and stream" {
    const a = std.testing.allocator;
    const body =
        \\{"model":"qwen4-35b-a3b","stream":true,"max_completion_tokens":256,
        \\"tools":[{"type":"function","function":{"name":"ls","parameters":{"type":"object"}}}],
        \\"messages":[{"role":"user","content":[{"type":"text","text":"List files"}]}]}
    ;
    var req = try parseOpenAiRequest(a, body);
    defer req.deinit(a);
    try std.testing.expectEqualStrings("qwen4-35b-a3b", req.model);
    try std.testing.expect(req.stream);
    try std.testing.expect(req.has_tools);
    try std.testing.expectEqual(@as(usize, 256), req.max_tokens);
    try std.testing.expectEqual(@as(usize, 2), req.messages.len);
    try std.testing.expectEqualStrings("system", req.messages[0].role);
    try std.testing.expect(std.mem.indexOf(u8, req.messages[0].content, "<tools>") != null);
    try std.testing.expectEqualStrings("user", req.messages[1].role);
    try std.testing.expectEqualStrings("List files", req.messages[1].content);
}

test "parseOpenAiRequest parses return_token_ids and no_drafts flags" {
    const a = std.testing.allocator;
    const body =
        \\{"model":"qwen4-35b-a3b","stream":false,"return_token_ids":true,"no_drafts":true,
        \\"messages":[{"role":"user","content":"hi"}]}
    ;
    var req = try parseOpenAiRequest(a, body);
    defer req.deinit(a);
    try std.testing.expect(req.return_token_ids);
    try std.testing.expect(req.no_drafts);
}

test "statsJson reports honest zero-spec invariant and last active state" {
    const a = std.testing.allocator;
    recordSpecStats(0, 0, 0, 0, 0, 0, 0, 0, 0, false);
    const off = try statsJson(a);
    defer a.free(off);
    try std.testing.expect(std.mem.indexOf(u8, off, "\"spec_decode_active\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, off, "\"offered\":0") != null);
    recordSpecStats(4, 2, 1, 3, 2, 0, 1000, 0, 0, true);
    const on = try statsJson(a);
    defer a.free(on);
    try std.testing.expect(std.mem.indexOf(u8, on, "\"spec_decode_active\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, on, "\"offered\":3") != null);
    try std.testing.expect(std.mem.indexOf(u8, on, "\"accepted\":2") != null);
}

test "appendTokenIdsJson emits a valid token id array" {
    const a = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.append(a, '{');
    try appendTokenIdsJson(a, &out, &[_]u32{ 7, 42, 120818 });
    try out.append(a, '}');
    try std.testing.expectEqualStrings("{\"token_ids\":[7,42,120818]}", out.items);
}

test "JobFifo preserves exact FIFO order across push and pop" {
    var fifo = JobFifo{};
    var dummy_cb: StreamCbCtx = undefined;
    const dummy_ev: WinJobHandle = if (comptime hrx.is_supported) @ptrFromInt(1) else 1;
    var j1 = QueuedJob{ .prompt_ids = &.{1}, .max_tokens = 10, .sampling = .{}, .cb_ctx = &dummy_cb, .done_ev = dummy_ev };
    var j2 = QueuedJob{ .prompt_ids = &.{2}, .max_tokens = 20, .sampling = .{}, .cb_ctx = &dummy_cb, .done_ev = dummy_ev };
    var j3 = QueuedJob{ .prompt_ids = &.{3}, .max_tokens = 30, .sampling = .{}, .cb_ctx = &dummy_cb, .done_ev = dummy_ev };

    fifo.push(&j1);
    fifo.push(&j2);
    fifo.push(&j3);
    try std.testing.expectEqual(@as(u32, 3), fifo.count.load(.acquire));
    try std.testing.expectEqual(@as(usize, 10), fifo.pop().?.max_tokens);
    try std.testing.expectEqual(@as(usize, 20), fifo.pop().?.max_tokens);
    try std.testing.expectEqual(@as(usize, 30), fifo.pop().?.max_tokens);
    try std.testing.expect(fifo.pop() == null);
    try std.testing.expectEqual(@as(u32, 0), fifo.count.load(.acquire));
}

test "loopback socket round-trip, disconnect detection, and SIGPIPE safety" {
    if (comptime !hrx.is_supported) return;
    var wsa: ws.WSAData = undefined;
    try std.testing.expectEqual(@as(i32, 0), ws.WSAStartup(0x0202, &wsa));
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    try std.testing.expect(srv != ws.INVALID_SOCKET);
    defer _ = ws.closesocket(srv);

    var bind_addr = ws.SockAddrIn{
        .sin_family = @intCast(ws.AF_INET),
        .sin_port = 0, // ephemeral port
        .sin_addr = .{ 127, 0, 0, 1 },
    };
    try std.testing.expectEqual(@as(i32, 0), sockBind(srv, &bind_addr, @sizeOf(ws.SockAddrIn)));
    var bound_addr: ws.SockAddrIn = undefined;
    var bound_len: i32 = @sizeOf(ws.SockAddrIn);
    const gsn = if (comptime hrx.is_windows) ws.getsockname(srv, &bound_addr, &bound_len) else ws.getsocknameWrap(srv, &bound_addr, &bound_len);
    try std.testing.expectEqual(@as(i32, 0), gsn);
    try std.testing.expect(bound_addr.sin_port != 0);
    try std.testing.expectEqual(@as(i32, 0), sockListen(srv, 4));

    const cli = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    try std.testing.expect(cli != ws.INVALID_SOCKET);
    const cr = if (comptime hrx.is_windows) ws.connect(cli, &bound_addr, @sizeOf(ws.SockAddrIn)) else ws.connectWrap(cli, &bound_addr, @sizeOf(ws.SockAddrIn));
    try std.testing.expectEqual(@as(i32, 0), cr);

    const peer = sockAccept(srv, null, null);
    try std.testing.expect(peer != ws.INVALID_SOCKET);
    defer _ = ws.closesocket(peer);

    // Connected peer must report open and round-trip bytes cleanly.
    try std.testing.expect(!isSocketClosed(peer));
    const msg = "ping";
    try std.testing.expectEqual(@as(i32, 4), sockSend(cli, msg.ptr, 4, 0));
    var rbuf: [16]u8 = undefined;
    try std.testing.expectEqual(@as(i32, 4), sockRecv(peer, &rbuf, 16, 0));
    try std.testing.expectEqualStrings("ping", rbuf[0..4]);
    try std.testing.expect(!isSocketClosed(peer));

    // Close client; server-side peer must detect disconnect cleanly and survive writes without SIGPIPE.
    _ = ws.closesocket(cli);
    var closed = false;
    var tries: usize = 0;
    while (tries < 50) : (tries += 1) {
        if (isSocketClosed(peer)) {
            closed = true;
            break;
        }
        hrx.win.Sleep(5);
    }
    try std.testing.expect(closed);
    // Write after peer close (twice to force RST/EPIPE on Linux); must not terminate with SIGPIPE.
    _ = sockSend(peer, msg.ptr, 4, 0);
    hrx.win.Sleep(5);
    _ = sockSend(peer, msg.ptr, 4, 0);
}

test "classifyEngineError maps HrxFailed and driver errors to 503, client errors to 400" {
    const hrx_c = classifyEngineError("HrxFailed");
    try std.testing.expectEqualStrings("503 Service Unavailable", hrx_c.http_status);
    try std.testing.expectEqualStrings("service_unavailable", hrx_c.error_type);
    try std.testing.expect(hrx_c.is_npu_error);

    try std.testing.expectEqualStrings("503 Service Unavailable", classifyEngineError("OutOfMemory").http_status);
    try std.testing.expectEqualStrings("503 Service Unavailable", classifyEngineError("VulkanSubmitFailed").http_status);
    try std.testing.expectEqualStrings("400 Bad Request", classifyEngineError("InvalidRequest").http_status);
    try std.testing.expectEqualStrings("400 Bad Request", classifyEngineError("InvalidJson").http_status);
    try std.testing.expectEqualStrings("400 Bad Request", classifyEngineError("SyntaxError").http_status);
    try std.testing.expectEqualStrings("400 Bad Request", classifyEngineError("UnexpectedEndOfInput").http_status);
    try std.testing.expectEqualStrings("400 Bad Request", classifyEngineError("SequenceTooLong").http_status);
    try std.testing.expectEqualStrings("500 Internal Server Error", classifyEngineError("UnexpectedError").http_status);
}

test "HealthTracker transitions healthy -> degraded (503) -> recovered (200) and emits valid JSON" {
    const a = std.testing.allocator;
    var ht = HealthTracker{ .degraded_threshold = 1 };
    try std.testing.expect(!ht.isDegraded());
    try std.testing.expectEqualStrings("200 OK", ht.httpStatus());
    try std.testing.expectEqualStrings("ok", ht.statusLabel());

    ht.recordHrxError("stream_synchronize: \"ert\" state 4\nline2\\path");
    ht.recordStreamReset();
    try std.testing.expect(ht.isDegraded());
    try std.testing.expectEqualStrings("503 Service Unavailable", ht.httpStatus());
    try std.testing.expectEqualStrings("degraded", ht.statusLabel());
    try std.testing.expectEqual(@as(u32, 1), ht.consecutive_hrx_errors.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), ht.total_hrx_errors.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), ht.stream_resets.load(.acquire));

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    try out.appendSlice(a, "{\"status\":\"degraded\"");
    try ht.appendTelemetryFields(a, &out);
    try out.append(a, '}');

    const parsed = try std.json.parseFromSlice(std.json.Value, a, out.items, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("degraded", parsed.value.object.get("status").?.string);
    try std.testing.expectEqual(@as(i64, 1), parsed.value.object.get("consecutive_hrx_errors").?.integer);
    try std.testing.expectEqual(@as(i64, 1), parsed.value.object.get("stream_resets").?.integer);

    // Recovery on next successful inference
    ht.recordSuccess();
    try std.testing.expect(!ht.isDegraded());
    try std.testing.expectEqualStrings("200 OK", ht.httpStatus());
    try std.testing.expectEqual(@as(u32, 0), ht.consecutive_hrx_errors.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), ht.total_hrx_errors.load(.acquire));

    // formatErrorJson escapes special characters cleanly
    const fe = try formatErrorJson(a, "HrxFailed", "stream_flush: \"bad\"\n\\err");
    defer a.free(fe.body);
    try std.testing.expectEqualStrings("503 Service Unavailable", fe.http_status);
    const err_parsed = try std.json.parseFromSlice(std.json.Value, a, fe.body, .{});
    defer err_parsed.deinit();
    try std.testing.expectEqualStrings("service_unavailable", err_parsed.value.object.get("error").?.object.get("type").?.string);
}

test "decodeChunked handles extensions, trailers, and rejects malformed or truncated chunks" {
    const a = std.testing.allocator;

    const ok1 = try decodeChunked(a, "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n");
    defer a.free(ok1);
    try std.testing.expectEqualStrings("hello world", ok1);

    const ok_empty = try decodeChunked(a, "0\r\n\r\n");
    defer a.free(ok_empty);
    try std.testing.expectEqualStrings("", ok_empty);

    const ok_ext = try decodeChunked(a, "5;ext=1;foo=bar\r\nhello\r\n0;last=yes\r\n\r\n");
    defer a.free(ok_ext);
    try std.testing.expectEqualStrings("hello", ok_ext);

    const ok_trailer = try decodeChunked(a, "5\r\nhello\r\n0\r\nX-Checksum: abc\r\n\r\n");
    defer a.free(ok_trailer);
    try std.testing.expectEqualStrings("hello", ok_trailer);

    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, ""));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, "5\r\nhello\r\n"));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, "5\r\nhel\r\n0\r\n\r\n"));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, "5\r\nhel"));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, "5\r\nhelloXY0\r\n\r\n"));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, "zz\r\nhello\r\n0\r\n\r\n"));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, ";ext\r\n0\r\n\r\n"));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, "0\r\n"));
    try std.testing.expectError(error.InvalidChunkedBody, decodeChunked(a, "0\r\nX-Trailer: 1\r\n"));
}

test "parseReloadHeadPath resolves JSON path, fallback --head, and rejects invalid inputs" {
    const a = std.testing.allocator;

    const p1 = try parseReloadHeadPath(a, "{\"path\":\"weights/new.chead\"}", "weights/old.chead");
    defer a.free(p1);
    try std.testing.expectEqualStrings("weights/new.chead", p1);

    const p2 = try parseReloadHeadPath(a, "", "weights/startup.khead");
    defer a.free(p2);
    try std.testing.expectEqualStrings("weights/startup.khead", p2);

    const p3 = try parseReloadHeadPath(a, "  \r\n  ", "weights/startup.khead");
    defer a.free(p3);
    try std.testing.expectEqualStrings("weights/startup.khead", p3);

    const p4 = try parseReloadHeadPath(a, "{}", "weights/startup.khead");
    defer a.free(p4);
    try std.testing.expectEqualStrings("weights/startup.khead", p4);

    try std.testing.expectError(error.MissingHeadPath, parseReloadHeadPath(a, "", null));
    try std.testing.expectError(error.MissingHeadPath, parseReloadHeadPath(a, "{}", null));
    try std.testing.expectError(error.MissingHeadPath, parseReloadHeadPath(a, "{\"path\":\"\"}", "weights/startup.khead"));
    try std.testing.expectError(error.MissingHeadPath, parseReloadHeadPath(a, "{\"path\":123}", "weights/startup.khead"));
    try std.testing.expectError(error.InvalidJson, parseReloadHeadPath(a, "{bad", "weights/startup.khead"));
    try std.testing.expectError(error.InvalidRequest, parseReloadHeadPath(a, "[]", "weights/startup.khead"));
}

pub fn splitCascade3ThinkContent(txt: []const u8, started_in_think: bool) struct { reasoning: []const u8, content: []const u8 } {
    if (std.mem.indexOf(u8, txt, "</think>")) |end_i| {
        const start_i = if (std.mem.indexOf(u8, txt[0..end_i], "<think>")) |si| si + "<think>".len else 0;
        return .{
            .reasoning = std.mem.trim(u8, txt[start_i..end_i], " \t\r\n"),
            .content = std.mem.trim(u8, txt[end_i + "</think>".len ..], " \t\r\n"),
        };
    }
    if (started_in_think) {
        const start_i = if (std.mem.indexOf(u8, txt, "<think>")) |si| si + "<think>".len else 0;
        return .{
            .reasoning = std.mem.trim(u8, txt[start_i..], " \t\r\n"),
            .content = "",
        };
    }
    return .{ .reasoning = "", .content = txt };
}

pub fn sampleCascade3Logits(
    logits: []const f32,
    greedy_tok: u32,
    recent: []const u32,
    sp: sampling.SamplingParams,
    rng: std.Random,
) u32 {
    if (sp.isPureGreedy() or logits.len == 0) return greedy_tok;
    var top = sampling.TopK32{};
    for (logits, 0..) |v, idx| {
        if (v > top.min_val) top.push(v, @intCast(idx));
    }
    return sampling.sampleTopK32(&top, recent, sp, rng);
}

test "sampleCascade3Logits respects pure-greedy and repeat_penalty" {
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const logits = [_]f32{ 1.0, 5.0, 4.5, 0.5 };
    const greedy = sampleCascade3Logits(&logits, 1, &.{1}, .{ .temperature = 0.0, .repeat_penalty = 1.0 }, rng);
    try std.testing.expectEqual(@as(u32, 1), greedy);

    // Strong repeat penalty suppresses token 1 (5.0 / 1.5 = 3.33 < 4.5), breaking greedy loops.
    const penalized = sampleCascade3Logits(&logits, 1, &.{1}, .{ .temperature = 0.0, .repeat_penalty = 1.5 }, rng);
    try std.testing.expectEqual(@as(u32, 2), penalized);
}

fn splitThinkContent(txt: []const u8) struct { reasoning: []const u8, content: []const u8 } {
    return splitCascade3ThinkContent(txt, false);
}

test "splitCascade3ThinkContent handles closed, unclosed, and non-thinking outputs" {
    const closed = splitCascade3ThinkContent("step 1\nstep 2\n</think>\nanswer", true);
    try std.testing.expectEqualStrings("step 1\nstep 2", closed.reasoning);
    try std.testing.expectEqualStrings("answer", closed.content);

    const truncated = splitCascade3ThinkContent("still reasoning without closing tag", true);
    try std.testing.expectEqualStrings("still reasoning without closing tag", truncated.reasoning);
    try std.testing.expectEqualStrings("", truncated.content);

    const plain = splitCascade3ThinkContent("direct answer", false);
    try std.testing.expectEqualStrings("", plain.reasoning);
    try std.testing.expectEqualStrings("direct answer", plain.content);
}

test "parseOpenAiRequest reads chat_template_kwargs.enable_thinking" {
    const a = std.testing.allocator;
    var r1 = try parseOpenAiRequest(a, "{\"model\":\"cascade3\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"chat_template_kwargs\":{\"enable_thinking\":false}}");
    defer r1.deinit(a);
    try std.testing.expectEqual(@as(?bool, false), r1.enable_thinking);

    var r2 = try parseOpenAiRequest(a, "{\"model\":\"cascade3\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"enable_thinking\":true}");
    defer r2.deinit(a);
    try std.testing.expectEqual(@as(?bool, true), r2.enable_thinking);
}

const Cascade3StreamState = struct {
    in_think: bool,
    in_tool_call: bool = false,
    has_tools: bool,
    think_as_content: bool = false,
    is_anthropic: bool = false,
    anth_sse: AnthropicSseState = .{},
    pending: std.ArrayList(u8) = .empty,

    fn deinit(self: *Cascade3StreamState, a: std.mem.Allocator) void {
        self.pending.deinit(a);
    }

    fn sendDelta(self: *Cascade3StreamState, a: std.mem.Allocator, cli: WinSocket, field: []const u8, text: []const u8) !void {
        if (text.len == 0) return;
        if (self.is_anthropic) {
            const is_th = std.mem.eql(u8, field, "reasoning_content");
            _ = self.anth_sse.emitText(a, cli, is_th, text);
            return;
        }
        var jbuf: std.ArrayList(u8) = .empty;
        defer jbuf.deinit(a);
        try jbuf.appendSlice(a, "data: {\"id\":\"chatcmpl-cascade3\",\"object\":\"chat.completion.chunk\",\"model\":\"nemotron-cascade-3-30b-a3b\",\"choices\":[{\"index\":0,\"delta\":{\"");
        try jbuf.appendSlice(a, field);
        try jbuf.appendSlice(a, "\":");
        try appendJsonEscaped(a, &jbuf, text);
        try jbuf.appendSlice(a, "},\"finish_reason\":null}]}\n\n");
        _ = sendAll(cli, jbuf.items);
    }

    fn pushAndEmit(self: *Cascade3StreamState, a: std.mem.Allocator, cli: WinSocket, piece: []const u8, stop_seqs: []const []const u8) !void {
        if (self.in_tool_call) return; // Tool-call XML is parsed and emitted once cleanly at end of stream.
        try self.pending.appendSlice(a, piece);

        while (true) {
            if (self.in_think) {
                if (std.mem.indexOf(u8, self.pending.items, "</think>")) |ei| {
                    const fld = if (self.think_as_content and !self.is_anthropic) "content" else "reasoning_content";
                    try self.sendDelta(a, cli, fld, self.pending.items[0..ei]);
                    var rest_start = ei + "</think>".len;
                    while (rest_start < self.pending.items.len and (self.pending.items[rest_start] == '\n' or self.pending.items[rest_start] == '\r')) : (rest_start += 1) {}
                    const rem = self.pending.items.len - rest_start;
                    if (rem > 0) std.mem.copyForwards(u8, self.pending.items[0..rem], self.pending.items[rest_start..]);
                    self.pending.items.len = rem;
                    self.in_think = false;
                    continue;
                }
                const hold = @max(partialMatchSingle(self.pending.items, "</think>"), partialMatchTailLen(self.pending.items, stop_seqs));
                if (self.pending.items.len > hold) {
                    const safe_n = completeUtf8PrefixLen(self.pending.items[0 .. self.pending.items.len - hold]);
                    if (safe_n > 0) {
                        const fld = if (self.think_as_content and !self.is_anthropic) "content" else "reasoning_content";
                        try self.sendDelta(a, cli, fld, self.pending.items[0..safe_n]);
                        const rem = self.pending.items.len - safe_n;
                        std.mem.copyForwards(u8, self.pending.items[0..rem], self.pending.items[safe_n..]);
                        self.pending.items.len = rem;
                    }
                }
                break;
            } else {
                if (self.has_tools) {
                    if (std.mem.indexOf(u8, self.pending.items, "<tool_call>")) |ti| {
                        try self.sendDelta(a, cli, "content", self.pending.items[0..ti]);
                        self.pending.clearRetainingCapacity();
                        self.in_tool_call = true;
                        break;
                    }
                }
                const tag_hold: usize = if (self.has_tools) partialMatchSingle(self.pending.items, "<tool_call>") else 0;
                const hold = @max(tag_hold, partialMatchTailLen(self.pending.items, stop_seqs));
                if (self.pending.items.len > hold) {
                    const safe_n = completeUtf8PrefixLen(self.pending.items[0 .. self.pending.items.len - hold]);
                    if (safe_n > 0) {
                        try self.sendDelta(a, cli, "content", self.pending.items[0..safe_n]);
                        const rem = self.pending.items.len - safe_n;
                        std.mem.copyForwards(u8, self.pending.items[0..rem], self.pending.items[safe_n..]);
                        self.pending.items.len = rem;
                    }
                }
                break;
            }
        }
    }

    fn flush(self: *Cascade3StreamState, a: std.mem.Allocator, cli: WinSocket, trim_tail: usize) !void {
        if (self.in_tool_call) return;
        if (trim_tail > 0 and trim_tail <= self.pending.items.len) {
            self.pending.items.len -= trim_tail;
        }
        if (self.pending.items.len == 0) return;
        const fld = if (self.in_think and (!self.think_as_content or self.is_anthropic)) "reasoning_content" else "content";
        try self.sendDelta(a, cli, fld, self.pending.items);
        self.pending.clearRetainingCapacity();
    }
};

fn cascade3MatchStopSeq(out_txt: []const u8, stop_seqs: []const []const u8) ?[]const u8 {
    for (stop_seqs) |st| {
        if (st.len > 0 and std.mem.endsWith(u8, out_txt, st)) return st;
    }
    return null;
}

test "cascade3MatchStopSeq detects matching suffix cleanly" {
    const stops = [_][]const u8{ "\n```", "STOP" };
    try std.testing.expectEqualStrings("\n```", cascade3MatchStopSeq("code\n```", &stops).?);
    try std.testing.expect(cascade3MatchStopSeq("code\n``", &stops) == null);
}

fn emitCascade3Token(
    a: std.mem.Allocator,
    cli: WinSocket,
    stream: bool,
    tok: u32,
    eng: *cascade3_npu.Cascade3Engine,
    out_txt: *std.ArrayList(u8),
    s_state: *Cascade3StreamState,
    stop_seqs: []const []const u8,
) !?[]const u8 {
    const piece = eng.tok.decodeToken(tok);
    try out_txt.appendSlice(a, piece);
    if (cascade3MatchStopSeq(out_txt.items, stop_seqs)) |matched_st| {
        const matched_stop = matched_st.len;
        out_txt.items.len -= matched_stop;
        if (stream) {
            if (piece.len > matched_stop) {
                try s_state.pushAndEmit(a, cli, piece[0 .. piece.len - matched_stop], &.{});
            } else {
                const trim_from_pending = matched_stop - piece.len;
                if (trim_from_pending <= s_state.pending.items.len) {
                    s_state.pending.items.len -= trim_from_pending;
                }
            }
        }
        return matched_st;
    }
    if (stream) {
        try s_state.pushAndEmit(a, cli, piece, stop_seqs);
    }
    return null;
}

const Cascade3LiveStats = struct {
    prefill_ms: f64 = 0.0,
    prefill_tps: f64 = 0.0,
    decode_ms: f64 = 0.0,
    decode_tps: f64 = 0.0,
    dflash_accepted: usize = 0,
    requests: usize = 0,
};

fn findSiblingCascade3Dflash(xdna_path: [*:0]const u8, out_buf: *[512]u8) ?[*:0]const u8 {
    const p = std.mem.span(xdna_path);
    const dir = std.fs.path.dirname(p) orelse ".";
    const candidates = [_][]const u8{
        "Cascade3-DFlash2-v1.xdna",
        "Cascade3-DFlash2.xdna",
        "cascade3-dflash2-v1.xdna",
        "cascade3-dflash2.xdna",
    };
    const sep: []const u8 = if (std.mem.indexOfScalar(u8, p, '\\') != null) "\\" else "/";
    for (candidates) |name| {
        const joined = std.fmt.bufPrint(out_buf[0..511], "{s}{s}{s}", .{ dir, sep, name }) catch continue;
        out_buf[joined.len] = 0;
        const z: [*:0]const u8 = @ptrCast(out_buf);
        const h = hrx.win.CreateFileA(z, hrx.win.GENERIC_READ, hrx.win.FILE_SHARE_READ, null, hrx.win.OPEN_EXISTING, hrx.win.FILE_ATTRIBUTE_NORMAL, null);
        if (@intFromPtr(h) != hrx.win.INVALID_HANDLE_VALUE) {
            _ = hrx.win.CloseHandle(h);
            return z;
        }
    }
    return null;
}

fn handleCascade3Conn(
    a: std.mem.Allocator,
    freq: i64,
    eng: *cascade3_npu.Cascade3Engine,
    dflash: ?*cascade3_dflash2.Cascade3DFlash2,
    d_st: *?cascade3_dflash2.Cascade3DFlash2State,
    snap: *?cascade3_npu.MambaSnapshot,
    prefix_cache: *cascade3_npu.Cascade3Engine.PrefixCache,
    live_stats: *Cascade3LiveStats,
    cli: WinSocket,
    id_start: u32,
    id_end: u32,
    id_think: u32,
    id_think_end: u32,
    default_think: bool,
    default_sp: sampling.SamplingParams,
) !void {
    defer _ = ws.closesocket(cli);
    const yes: c_int = 1;
    _ = sockSetOpt(cli, ws.IPPROTO_TCP, ws.TCP_NODELAY, @ptrCast(&yes), @sizeOf(c_int));
    setSocketRecvTimeoutMs(cli, DEFAULT_RECV_TIMEOUT_MS);

    var req_http = readHttpRequest(a, cli) orelse return;
    defer req_http.deinit(a);
    const method = req_http.method;
    const path = req_http.path;
    const body = req_http.body;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        _ = sendAll(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        var hb: [448]u8 = undefined;
        const hj = std.fmt.bufPrint(&hb, "{{\"status\":\"ok\",\"engine\":\"trihelix\",\"version\":\"1.0.0\",\"model\":\"nemotron-cascade-3-30b-a3b\",\"dflash2\":{},\"vk_gpu\":{},\"vk_pct\":{d},\"npu\":{},\"decode_tok_s\":{d:.2},\"prefill_tok_s\":{d:.2},\"requests\":{d}}}", .{
            dflash != null,
            eng.vk_ctx != null,
            if (eng.vk_ctx != null) eng.vk_pct else 0,
            eng.npu != null,
            live_stats.decode_tps,
            live_stats.prefill_tps,
            live_stats.requests,
        }) catch "{\"status\":\"ok\"}";
        sendHttpJson(a, cli, "200 OK", hj);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        sendHttpJson(a, cli, "200 OK", "{\"object\":\"list\",\"data\":[{\"id\":\"nemotron-cascade-3-30b-a3b\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"context_window\":16384,\"trihelix\":{\"engine\":\"avx512-cpu\",\"capabilities\":[\"chat\",\"streaming\",\"reasoning\"],\"recommended_role\":\"implementor\"}}]}");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/stats")) {
        sendStatsJson(a, cli);
        return;
    }
    const is_c3_openai = std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/chat/completions");
    const is_c3_anthropic = std.mem.eql(u8, path, "/v1/messages") or std.mem.eql(u8, path, "/messages");
    const is_c3_count = std.mem.eql(u8, path, "/v1/messages/count_tokens") or std.mem.eql(u8, path, "/messages/count_tokens");
    if (!std.mem.eql(u8, method, "POST") or (!is_c3_openai and !is_c3_anthropic and !is_c3_count)) {
        _ = sendAll(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    var req = (if (is_c3_anthropic or is_c3_count) parseAnthropicRequest(a, body, is_c3_count) else parseOpenAiRequest(a, body)) catch {
        const err_j = if (is_c3_anthropic or is_c3_count)
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Invalid JSON or missing messages array\"}}"
        else
            "{\"error\":{\"message\":\"Invalid JSON or missing messages array\",\"type\":\"invalid_request_error\"}}";
        sendHttpJson(a, cli, "400 Bad Request", err_j);
        return;
    };
    defer req.deinit(a);

    const enable_thinking = req.enable_thinking orelse default_think;
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    // Nemotron-Labs-Cascade-3-30B-A3B uses add_bos_token=false and official chat_template.jinja:
    // ChatML turns with `<think></think>` prefix on prior assistant turns and `<think>` (or `<think></think>`)
    // appended to the generation prompt.
    var system_end: usize = 0;
    for (req.messages, 0..) |m, mi| {
        try ids.append(a, id_start);
        if (std.mem.eql(u8, m.role, "tool")) {
            try eng.tok.encodeText("tool\n<tool_response>\n", &ids);
            try eng.tok.encodeText(m.content, &ids);
            try eng.tok.encodeText("\n</tool_response>\n", &ids);
        } else {
            try eng.tok.encodeText(m.role, &ids);
            try eng.tok.encodeText("\n", &ids);
            if (std.mem.eql(u8, m.role, "assistant") and
                std.mem.indexOf(u8, m.content, "<think>") == null and
                std.mem.indexOf(u8, m.content, "</think>") == null)
            {
                try ids.append(a, id_think);
                try ids.append(a, id_think_end);
            }
            try eng.tok.encodeText(m.content, &ids);
        }
        try ids.append(a, id_end);
        try eng.tok.encodeText("\n", &ids);
        if (mi == 0 and std.mem.eql(u8, m.role, "system")) {
            system_end = ids.items.len;
        }
    }
    const pre_asst_end = ids.items.len;
    try ids.append(a, id_start);
    try eng.tok.encodeText("assistant\n", &ids);
    if (enable_thinking) {
        try ids.append(a, id_think);
    } else {
        try ids.append(a, id_think);
        try ids.append(a, id_think_end);
    }

    if (is_c3_count) {
        var cb: [64]u8 = undefined;
        const cj = std.fmt.bufPrint(&cb, "{{\"input_tokens\":{d}}}", .{ids.items.len}) catch "{\"input_tokens\":0}";
        sendHttpJson(a, cli, "200 OK", cj);
        return;
    }

    if (ids.items.len >= cascade3_npu.MAX_CTX) {
        var eb: [256]u8 = undefined;
        const ej = std.fmt.bufPrint(&eb, "{{\"error\":{{\"message\":\"Prompt length ({d} tokens) exceeds Cascade-3 context limit ({d})\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}}}", .{
            ids.items.len, cascade3_npu.MAX_CTX,
        }) catch "{\"error\":{\"message\":\"Prompt exceeds context limit\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";
        sendHttpJson(a, cli, "400 Bad Request", ej);
        return;
    }

    var t0: i64 = 0;
    var t1: i64 = 0;
    var t2: i64 = 0;
    _ = hrx.win.QueryPerformanceCounter(&t0);

    const sp = sampling.SamplingParams{
        .temperature = req.temperature orelse default_sp.temperature,
        .top_p = req.top_p orelse default_sp.top_p,
        .min_p = default_sp.min_p,
        .repeat_penalty = req.repeat_penalty orelse default_sp.repeat_penalty,
        .no_drafts = req.no_drafts,
    };
    var prng = std.Random.DefaultPrng.init(@as(u64, @bitCast(t0)) ^ (@as(u64, live_stats.requests) *% 0x9e3779b97f4a7c15));
    const rng = prng.random();

    const use_dflash = if (req.no_drafts or !sp.isPureGreedy()) null else dflash;
    var cached_tokens: usize = 0;
    var next_tok: u32 = 0;
    if (use_dflash) |df| {
        eng.resetState();
        d_st.*.?.resetContext();
        next_tok = try eng.prefillTokensWithDflash(ids.items, df, &(d_st.*.?));
    } else {
        cached_tokens = prefix_cache.restoreBest(a, eng, ids.items);
        var pf_pos = cached_tokens;
        if (pf_pos == 0) eng.resetState();
        if (system_end >= 32 and system_end > pf_pos and system_end < ids.items.len) {
            _ = try eng.prefillTokensFrom(ids.items[pf_pos..system_end], pf_pos);
            prefix_cache.saveCurrent(a, eng, ids.items[0..system_end]);
            pf_pos = system_end;
        }
        if (pre_asst_end >= 32 and pre_asst_end > pf_pos and pre_asst_end < ids.items.len) {
            _ = try eng.prefillTokensFrom(ids.items[pf_pos..pre_asst_end], pf_pos);
            prefix_cache.saveCurrent(a, eng, ids.items[0..pre_asst_end]);
            pf_pos = pre_asst_end;
        }
        next_tok = try eng.prefillTokensFrom(ids.items[pf_pos..], pf_pos);
        next_tok = sampleCascade3Logits(eng.logits_buf, next_tok, ids.items, sp, rng);
    }
    _ = hrx.win.QueryPerformanceCounter(&t1);

    var pos = ids.items.len;
    const avail_ctx = cascade3_npu.MAX_CTX -| pos;
    const max_gen = @min(req.max_tokens, avail_ctx);

    var c3_msg_id_buf: [48]u8 = undefined;
    const c3_msg_id = std.fmt.bufPrint(&c3_msg_id_buf, "msg_cascade3_{d}", .{live_stats.requests + 1}) catch "msg_cascade3";
    if (req.stream) {
        _ = sendAll(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
        if (is_c3_anthropic) {
            _ = AnthropicSseState.sendMessageStart(a, cli, c3_msg_id, req.model, ids.items.len, cached_tokens);
        }
    }

    var s_state = Cascade3StreamState{
        .in_think = enable_thinking,
        .has_tools = req.has_tools,
        .think_as_content = readEnvBool("TRIHELIX_THINK_AS_CONTENT", false),
        .is_anthropic = is_c3_anthropic,
    };
    defer s_state.deinit(a);

    var out_txt: std.ArrayList(u8) = .empty;
    defer out_txt.deinit(a);
    var out_ids: std.ArrayList(u32) = .empty;
    defer out_ids.deinit(a);
    var gen_cnt: usize = 0;
    var total_accepted: usize = 0;
    var spec_offered: usize = 0;
    var spec_rounds: usize = 0;
    var hit_eos = false;
    var matched_stop_seq: ?[]const u8 = null;
    while (gen_cnt < max_gen and pos < cascade3_npu.MAX_CTX) {
        if (next_tok == id_end or next_tok == eng.tok.eos_id) {
            hit_eos = true;
            break;
        }
        if (use_dflash) |df| {
            const room_ctx = cascade3_npu.MAX_CTX - pos;
            const room_gen = max_gen - gen_cnt;
            const cap_draft = @min(room_ctx, room_gen);
            if (cap_draft >= 2) {
                const max_drafts = @min(cascade3_dflash2.MASK_ROWS, cap_draft - 1);
                const prop = try df.propose(eng, &(d_st.*.?), next_tok, pos, max_drafts, -1, false, null);
                const w = prop.verify_width;
                if (w > 0) {
                    spec_offered += w;
                    spec_rounds += 1;
                    eng.saveMambaSnapshot(&(snap.*.?));
                    var vtoks: [cascade3_dflash2.BLOCK_SIZE]u32 = undefined;
                    var vout: [cascade3_dflash2.BLOCK_SIZE]u32 = undefined;
                    vtoks[0] = next_tok;
                    for (0..w) |j| vtoks[1 + j] = prop.tokens[j];
                    _ = try eng.stepChunkPrefillOrVerify(vtoks[0 .. 1 + w], pos, vout[0 .. 1 + w]);

                    var accepted: usize = 0;
                    while (accepted < w and vout[accepted] == prop.tokens[accepted]) : (accepted += 1) {}
                    total_accepted += accepted;

                    if (req.return_token_ids) try out_ids.append(a, next_tok);
                    const stop0 = try emitCascade3Token(a, cli, req.stream, next_tok, eng, &out_txt, &s_state, req.stop_seqs);
                    gen_cnt += 1;
                    pos += 1;

                    var committed_extra: usize = 0;
                    var stopped = (stop0 != null or gen_cnt >= max_gen or pos >= cascade3_npu.MAX_CTX);
                    if (stop0) |st0| {
                        hit_eos = true;
                        matched_stop_seq = st0;
                    }
                    if (!stopped) {
                        for (0..accepted) |j| {
                            const dt = prop.tokens[j];
                            if (dt == id_end or dt == eng.tok.eos_id) {
                                hit_eos = true;
                                stopped = true;
                                break;
                            }
                            if (req.return_token_ids) try out_ids.append(a, dt);
                            const stopj = try emitCascade3Token(a, cli, req.stream, dt, eng, &out_txt, &s_state, req.stop_seqs);
                            gen_cnt += 1;
                            pos += 1;
                            committed_extra += 1;
                            if (stopj) |stj| {
                                hit_eos = true;
                                matched_stop_seq = stj;
                                stopped = true;
                                break;
                            }
                            if (gen_cnt >= max_gen or pos >= cascade3_npu.MAX_CTX) {
                                stopped = true;
                                break;
                            }
                        }
                    }

                    const n_keep = 1 + committed_extra;
                    df.injectCommitted(&eng.pool, &(d_st.*.?), eng.dflash_taps, n_keep, pos - n_keep);
                    d_st.*.?.noteVerifyOutcome(&prop.top_probs, w, accepted, stopped, pos);
                    if (accepted < w) {
                        eng.restoreMambaSnapshot(&(snap.*.?));
                        eng.replayMambaStateFromCache(n_keep);
                    }
                    next_tok = vout[committed_extra];
                    if (stopped) break;
                    continue;
                }
            }
        }

        try out_ids.append(a, next_tok);
        const stop_hit = try emitCascade3Token(a, cli, req.stream, next_tok, eng, &out_txt, &s_state, req.stop_seqs);
        gen_cnt += 1;
        if (stop_hit) |st| {
            hit_eos = true;
            matched_stop_seq = st;
            break;
        }
        if (pos + 1 >= cascade3_npu.MAX_CTX) break;
        const greedy_next = try eng.stepToken(next_tok, pos);
        next_tok = sampleCascade3Logits(eng.logits_buf, greedy_next, out_ids.items, sp, rng);
        if (use_dflash) |df| df.injectCommitted(&eng.pool, &(d_st.*.?), eng.dflash_taps, 1, pos);
        pos += 1;
    }

    // Save post-decode prefix checkpoint (prompt + generated tokens) so multi-turn chats reuse Turn N's answer too!
    if (use_dflash == null and pos > ids.items.len and pos >= 64) {
        const gen_stepped = @min(pos - ids.items.len, out_ids.items.len);
        if (gen_stepped >= 16) {
            if (a.alloc(u32, ids.items.len + gen_stepped)) |full_toks| {
                defer a.free(full_toks);
                @memcpy(full_toks[0..ids.items.len], ids.items);
                @memcpy(full_toks[ids.items.len..], out_ids.items[0..gen_stepped]);
                prefix_cache.saveCurrent(a, eng, full_toks);
            } else |_| {}
        }
    }

    _ = hrx.win.QueryPerformanceCounter(&t2);
    const f_hz: f64 = if (freq > 0) @floatFromInt(freq) else 1_000_000_000.0;
    const pf_ms: f64 = @max(0.01, @as(f64, @floatFromInt(t1 - t0)) * 1000.0 / f_hz);
    const dec_ms: f64 = @max(0.01, @as(f64, @floatFromInt(t2 - t1)) * 1000.0 / f_hz);
    const new_pf_toks = ids.items.len - cached_tokens;
    const pf_tps: f64 = @as(f64, @floatFromInt(new_pf_toks)) * 1000.0 / pf_ms;
    const dec_tps: f64 = if (gen_cnt > 0) @as(f64, @floatFromInt(gen_cnt)) * 1000.0 / dec_ms else 0.0;

    live_stats.prefill_ms = pf_ms;
    live_stats.prefill_tps = pf_tps;
    live_stats.decode_ms = dec_ms;
    live_stats.decode_tps = dec_tps;
    live_stats.dflash_accepted = total_accepted;
    live_stats.requests += 1;
    recordSpecStats(ids.items.len, gen_cnt, spec_rounds, spec_offered, total_accepted, 0, 0, 0, 0, spec_offered > 0);

    const split = splitCascade3ThinkContent(out_txt.items, enable_thinking);
    var parsed_tc: ?ParsedCompletion = null;
    defer if (parsed_tc) |*ptc| ptc.deinit(a);
    if (req.has_tools) {
        parsed_tc = try parseToolCalls(a, split.content);
    }
    const has_tc = (parsed_tc != null and parsed_tc.?.tool_calls.len > 0);
    const finish_reason: []const u8 = if (has_tc) "tool_calls" else if (hit_eos) "stop" else "length";

    logf("[serve-cascade3] 200 POST {s} stream={s} | pp={d} (cached={d}, {d:.1} tok/s, {d:.0}ms) | tg={d} ({d:.2} tok/s, {d:.0}ms) | finish={s} | dflash2={} (acc={d})\n", .{
        path, if (req.stream) "true" else "false", ids.items.len, cached_tokens, pf_tps, pf_ms, gen_cnt, dec_tps, dec_ms, finish_reason, dflash != null, total_accepted,
    });

    if (is_c3_anthropic) {
        const anth_stop = mapAnthropicStopReason(has_tc, matched_stop_seq, finish_reason);
        const tcs: []const ParsedToolCall = if (parsed_tc) |ptc| ptc.tool_calls else &.{};
        const clean_txt: []const u8 = if (parsed_tc) |ptc| ptc.clean_text else split.content;
        if (req.stream) {
            try s_state.flush(a, cli, 0);
            for (tcs, 0..) |tc, ti| {
                _ = s_state.anth_sse.emitToolUse(a, cli, live_stats.requests, ti, tc);
            }
            _ = s_state.anth_sse.sendMessageEnd(a, cli, anth_stop, matched_stop_seq, gen_cnt);
        } else {
            const aj = try buildAnthropicMessageJson(
                a,
                c3_msg_id,
                req.model,
                split.reasoning,
                clean_txt,
                tcs,
                live_stats.requests,
                anth_stop,
                matched_stop_seq,
                ids.items.len,
                cached_tokens,
                gen_cnt,
            );
            defer a.free(aj);
            sendHttpJson(a, cli, "200 OK", aj);
        }
        return;
    }

    if (req.stream) {
        try s_state.flush(a, cli, 0);
        if (has_tc) {
            var tcb: std.ArrayList(u8) = .empty;
            defer tcb.deinit(a);
            try tcb.appendSlice(a, "data: {\"id\":\"chatcmpl-cascade3\",\"object\":\"chat.completion.chunk\",\"model\":\"nemotron-cascade-3-30b-a3b\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":");
            try buildToolCallsJson(a, &tcb, live_stats.requests, parsed_tc.?.tool_calls);
            try tcb.appendSlice(a, "},\"finish_reason\":null}]}\n\n");
            _ = sendAll(cli, tcb.items);
        }
        var sb: [768]u8 = undefined;
        const fin = std.fmt.bufPrint(
            &sb,
            "data: {{\"id\":\"chatcmpl-cascade3\",\"object\":\"chat.completion.chunk\",\"model\":\"nemotron-cascade-3-30b-a3b\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.1},\"prompt_per_second\":{d:.1},\"predicted_ms\":{d:.1},\"predicted_per_second\":{d:.2},\"dflash2\":{},\"dflash2_accepted\":{d}}}}}\n\ndata: [DONE]\n\n",
            .{ finish_reason, ids.items.len, cached_tokens, gen_cnt, ids.items.len + gen_cnt, pf_ms, pf_tps, dec_ms, dec_tps, dflash != null, total_accepted },
        ) catch "data: [DONE]\n\n";
        if (req.return_token_ids) {
            var fbuf: std.ArrayList(u8) = .empty;
            defer fbuf.deinit(a);
            try fbuf.appendSlice(a, fin);
            const done = "data: [DONE]\n\n";
            if (std.mem.endsWith(u8, fbuf.items, done)) fbuf.items.len -= done.len;
            try fbuf.appendSlice(a, "data: {\"id\":\"chatcmpl-cascade3\",\"object\":\"chat.completion.chunk\",\"model\":\"nemotron-cascade-3-30b-a3b\",\"choices\":[],");
            try appendTokenIdsJson(a, &fbuf, out_ids.items);
            try fbuf.appendSlice(a, "}\n\ndata: [DONE]\n\n");
            _ = sendAll(cli, fbuf.items);
        } else {
            _ = sendAll(cli, fin);
        }
        return;
    }

    var resp_buf: std.ArrayList(u8) = .empty;
    defer resp_buf.deinit(a);
    try resp_buf.appendSlice(a, "{\"id\":\"chatcmpl-cascade3\",\"object\":\"chat.completion\",\"model\":\"nemotron-cascade-3-30b-a3b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (has_tc and parsed_tc.?.clean_text.len == 0) {
        try resp_buf.appendSlice(a, "null");
    } else {
        try appendJsonEscaped(a, &resp_buf, if (parsed_tc) |ptc| ptc.clean_text else split.content);
    }
    if (split.reasoning.len > 0) {
        try resp_buf.appendSlice(a, ",\"reasoning_content\":");
        try appendJsonEscaped(a, &resp_buf, split.reasoning);
    }
    if (has_tc) {
        try resp_buf.appendSlice(a, ",\"tool_calls\":");
        try buildToolCallsJson(a, &resp_buf, live_stats.requests, parsed_tc.?.tool_calls);
    }
    var ub: [448]u8 = undefined;
    const tail = std.fmt.bufPrint(&ub, "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"prompt_ms\":{d:.1},\"prompt_per_second\":{d:.1},\"predicted_ms\":{d:.1},\"predicted_per_second\":{d:.2},\"dflash2\":{},\"dflash2_accepted\":{d}}}}}", .{
        finish_reason, ids.items.len, cached_tokens, gen_cnt, ids.items.len + gen_cnt, pf_ms, pf_tps, dec_ms, dec_tps, dflash != null, total_accepted,
    }) catch "}}]}";
    try resp_buf.appendSlice(a, tail);
    if (req.return_token_ids) {
        if (resp_buf.items.len > 0 and resp_buf.items[resp_buf.items.len - 1] == '}') resp_buf.items.len -= 1;
        try resp_buf.append(a, ',');
        try appendTokenIdsJson(a, &resp_buf, out_ids.items);
        try resp_buf.append(a, '}');
    }
    sendHttpJson(a, cli, "200 OK", resp_buf.items);
}

pub fn serveCascade3(
    a: std.mem.Allocator,
    freq: i64,
    xdna_path: [*:0]const u8,
    host: []const u8,
    port: u16,
    npu_ctx: ?*hrx.Context,
    npu_dir: ?[]const u8,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const eng = try cascade3_npu.Cascade3Engine.initWithNpu(a, freq, xdna_path, npu_ctx, npu_dir, 0);
    defer eng.deinit();

    var dflash: ?*cascade3_dflash2.Cascade3DFlash2 = null;
    var d_st: ?cascade3_dflash2.Cascade3DFlash2State = null;
    var snap: ?cascade3_npu.MambaSnapshot = null;
    var df_buf: [512]u8 = @splat(0);
    if (hrx.getEnvCompat("TRIHELIX_CASCADE3_DFLASH", &df_buf)) |s_df| {
        if (s_df.len > 0 and !std.mem.eql(u8, s_df, "0") and !std.mem.eql(u8, s_df, "off")) {
            df_buf[s_df.len] = 0;
            const dfp: [*:0]const u8 = @ptrCast(&df_buf);
            dflash = cascade3_dflash2.Cascade3DFlash2.init(a, &eng.pool, dfp, eng.npu, -1) catch |err| blk_df: {
                logf("[serve-cascade3] Warning: failed to load DFlash2 drafter {s}: {s}\n", .{ s_df, @errorName(err) });
                break :blk_df null;
            };
            if (dflash) |df| {
                try eng.enableDflashTaps(df.target_layers);
                d_st = try cascade3_dflash2.Cascade3DFlash2State.init(a);
                snap = try cascade3_npu.MambaSnapshot.init(a);
                logf("[serve-cascade3] Loaded opt-in DFlash2 speculative drafter: {s}\n", .{s_df});
            }
        }
    }
    defer if (snap) |*s| s.deinit(a);
    defer if (d_st) |*st| st.deinit(a);
    defer if (dflash) |df| df.deinit();

    var live_stats: Cascade3LiveStats = .{};
    var prefix_cache = cascade3_npu.Cascade3Engine.PrefixCache{};
    defer prefix_cache.deinit(a);
    var sess_buf: [512]u8 = @splat(0);
    if (hrx.getEnvCompat("TRIHELIX_SESSION_DIR", &sess_buf)) |sdir| {
        if (sdir.len > 0) {
            prefix_cache.session_dir = sdir;
            logf("[serve-cascade3] Persistent NVMe session cache enabled: {s}\n", .{sdir});
        }
    }

    var wsa: ws.WSAData = undefined;
    if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketFailed;
    defer _ = ws.closesocket(srv);

    const yes: c_int = 1;
    _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr = ws.SockAddrIn{
        .sin_family = ws.AF_INET,
        .sin_port = ws.htons(port),
        .sin_addr = parseIpv4(host),
    };
    if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (sockListen(srv, 16) != 0) return error.ListenFailed;

    logf("[trihelix] Cascade-3 OpenAI server listening on http://{s}:{d} (model=nemotron-cascade-3-30b-a3b, dflash2={}, vk_gpu={})\n", .{
        host, port, dflash != null, eng.vk_ctx != null,
    });

    const id_start = eng.tok.piece_to_id.get("<|im_start|>") orelse 10;
    const id_end = eng.tok.piece_to_id.get("<|im_end|>") orelse 11;
    const id_think = eng.tok.piece_to_id.get("<think>") orelse 12;
    const id_think_end = eng.tok.piece_to_id.get("</think>") orelse 13;
    const default_think = readEnvBool("TRIHELIX_THINK", true);
    const default_sp = sampling.SamplingParams{
        .temperature = readEnvF32("TRIHELIX_TEMP", 0.6),
        .top_p = readEnvF32("TRIHELIX_TOP_P", 0.95),
        .min_p = readEnvF32("TRIHELIX_MIN_P", 0.05),
        .repeat_penalty = readEnvF32("TRIHELIX_REPEAT_PENALTY", 1.05),
    };

    while (true) {
        eng.pool.setIdle(true);
        const cli = sockAccept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        eng.pool.setIdle(false);
        handleCascade3Conn(a, freq, eng, dflash, &d_st, &snap, &prefix_cache, &live_stats, cli, id_start, id_end, id_think, id_think_end, default_think, default_sp) catch |err| {
            logf("[serve-cascade3] transient request error: {s}\n", .{@errorName(err)});
        };
    }
}

fn decodeDataUriOrBase64(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, s, "data:")) {
        const comma = std.mem.indexOfScalar(u8, s, ',') orelse return error.InvalidDataUri;
        s = s[comma + 1 ..];
    }
    const dec = std.base64.Base64DecoderWithIgnore.init(std.base64.standard_alphabet_chars, '=', " \t\r\n");
    const max_sz = dec.calcSizeUpperBound(s.len);
    const out = try a.alloc(u8, max_sz);
    errdefer a.free(out);
    const n = try dec.decode(out, s);
    if (n == out.len) return out;
    return try a.realloc(out, n);
}

fn parseEmbedPartObject(
    a: std.mem.Allocator,
    obj: std.json.ObjectMap,
    parts: *std.ArrayList(embedding_gemma2.MultimodalPart),
    owned_bufs: *std.ArrayList([]u8),
    owned_frame_lists: *std.ArrayList([][]const u8),
) !void {
    const ptype_v = obj.get("type") orelse return error.InvalidPart;
    if (ptype_v != .string) return error.InvalidPart;
    const ptype = ptype_v.string;

    if (std.mem.eql(u8, ptype, "text")) {
        const tv = obj.get("text") orelse return error.InvalidPart;
        if (tv != .string) return error.InvalidPart;
        try parts.append(a, .{ .text = tv.string });
        return;
    }
    if (std.mem.eql(u8, ptype, "image_url") or std.mem.eql(u8, ptype, "image")) {
        var b64_s: ?[]const u8 = null;
        if (obj.get("image_url")) |iu| {
            if (iu == .string) b64_s = iu.string else if (iu == .object) {
                if (iu.object.get("url")) |u| if (u == .string) {
                    b64_s = u.string;
                };
            }
        } else if (obj.get("data")) |dv| {
            if (dv == .string) b64_s = dv.string;
        }
        const bytes = try decodeDataUriOrBase64(a, b64_s orelse return error.InvalidPart);
        try owned_bufs.append(a, bytes);
        try parts.append(a, .{ .image_bytes = bytes });
        return;
    }
    if (std.mem.eql(u8, ptype, "input_audio") or std.mem.eql(u8, ptype, "audio")) {
        var b64_s: ?[]const u8 = null;
        if (obj.get("input_audio")) |ia| {
            if (ia == .object) {
                if (ia.object.get("data")) |d| if (d == .string) {
                    b64_s = d.string;
                };
            } else if (ia == .string) b64_s = ia.string;
        } else if (obj.get("data")) |dv| {
            if (dv == .string) b64_s = dv.string;
        }
        const bytes = try decodeDataUriOrBase64(a, b64_s orelse return error.InvalidPart);
        try owned_bufs.append(a, bytes);
        try parts.append(a, .{ .audio_wav_bytes = bytes });
        return;
    }
    if (std.mem.eql(u8, ptype, "video_frames") or std.mem.eql(u8, ptype, "video")) {
        const fv = obj.get("frames") orelse obj.get("urls") orelse return error.InvalidPart;
        if (fv != .array or fv.array.items.len == 0) return error.InvalidPart;
        var flist: std.ArrayList([]const u8) = .empty;
        defer flist.deinit(a);
        for (fv.array.items) |it| {
            if (it != .string) return error.InvalidPart;
            const bytes = try decodeDataUriOrBase64(a, it.string);
            try owned_bufs.append(a, bytes);
            try flist.append(a, bytes);
        }
        const owned = try flist.toOwnedSlice(a);
        try owned_frame_lists.append(a, owned);
        try parts.append(a, .{ .video_frames_bytes = owned });
        return;
    }
    return error.UnsupportedPartType;
}

fn handleEmbedConn(
    a: std.mem.Allocator,
    eng: *embedding_gemma2.EmbeddingGemma2Engine,
    cli: WinSocket,
) !void {
    defer _ = ws.closesocket(cli);
    const yes: c_int = 1;
    _ = sockSetOpt(cli, ws.IPPROTO_TCP, ws.TCP_NODELAY, @ptrCast(&yes), @sizeOf(c_int));
    setSocketRecvTimeoutMs(cli, DEFAULT_RECV_TIMEOUT_MS);

    var req_http = readHttpRequest(a, cli) orelse return;
    defer req_http.deinit(a);
    const method = req_http.method;
    const path = req_http.path;
    const body = req_http.body;

    if (std.mem.eql(u8, method, "OPTIONS")) {
        _ = sendAll(cli, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        var hb: [256]u8 = undefined;
        const hjson = std.fmt.bufPrint(
            &hb,
            "{{\"status\":\"ok\",\"engine\":\"trihelix\",\"version\":\"1.0.0\",\"model\":\"embeddinggemma-2\",\"embedding_dim\":768,\"vision\":{},\"audio\":{},\"gpu_used_pct\":0}}",
            .{ eng.hasVision(), eng.hasAudio() },
        ) catch "{\"status\":\"ok\"}";
        sendHttpJson(a, cli, "200 OK", hjson);
        return;
    }
    if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/v1/models") or std.mem.eql(u8, path, "/models"))) {
        var mb: [512]u8 = undefined;
        const ms = std.fmt.bufPrint(
            &mb,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"embeddinggemma-2\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"embedding_dim\":768,\"trihelix\":{{\"engine\":\"avx512-cpu\",\"capabilities\":[\"embeddings\"{s}{s}],\"recommended_role\":\"embeddings\"}}}}]}}",
            .{ if (eng.hasVision()) ",\"vision\"" else "", if (eng.hasAudio()) ",\"audio\"" else "" },
        ) catch "{}";
        sendHttpJson(a, cli, "200 OK", ms);
        return;
    }
    if (!std.mem.eql(u8, method, "POST") or (!std.mem.eql(u8, path, "/v1/embeddings") and !std.mem.eql(u8, path, "/embeddings"))) {
        sendHttpJson(a, cli, "404 Not Found", "{\"error\":{\"message\":\"This server is Embeddings only; use POST /v1/embeddings\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch {
        sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Expected JSON object\",\"type\":\"invalid_request_error\"}}");
        return;
    }
    const obj = parsed.value.object;
    const in_val = obj.get("input") orelse {
        sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Missing input field\",\"type\":\"invalid_request_error\"}}");
        return;
    };
    var out_dim: usize = embedding_gemma2.EMBED_DIM;
    if (obj.get("dimensions")) |dv| {
        if (dv == .integer and dv.integer > 0) {
            out_dim = @min(@as(usize, @intCast(dv.integer)), embedding_gemma2.EMBED_DIM);
        }
    }
    const prompt_name_opt: ?[]const u8 = if (obj.get("prompt_name")) |pv| (if (pv == .string) pv.string else null) else null;

    var item_vals: std.ArrayList(std.json.Value) = .empty;
    defer item_vals.deinit(a);
    switch (in_val) {
        .string, .object => try item_vals.append(a, in_val),
        .array => |arr| {
            if (arr.items.len == 0) {
                sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"input cannot be empty\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            // If first item is a typed content part object (`{"type": ...}`), treat the whole array as one multimodal item
            if (arr.items[0] == .object and arr.items[0].object.get("type") != null) {
                try item_vals.append(a, in_val);
            } else {
                for (arr.items) |it| try item_vals.append(a, it);
            }
        },
        else => {
            sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"input must be a string, part object, or array\",\"type\":\"invalid_request_error\"}}");
            return;
        },
    }

    var resp: std.ArrayList(u8) = .empty;
    defer resp.deinit(a);
    try resp.appendSlice(a, "{\"object\":\"list\",\"data\":[");
    var total_toks: usize = 0;

    for (item_vals.items, 0..) |item_v, idx| {
        if (idx > 0) try resp.append(a, ',');
        var er: embedding_gemma2.EmbedResult = undefined;
        switch (item_v) {
            .string => |txt| {
                er = try eng.embedText(txt, prompt_name_opt, out_dim);
            },
            .object, .array => {
                var parts: std.ArrayList(embedding_gemma2.MultimodalPart) = .empty;
                defer parts.deinit(a);
                var owned_bufs: std.ArrayList([]u8) = .empty;
                defer {
                    for (owned_bufs.items) |b| a.free(b);
                    owned_bufs.deinit(a);
                }
                var owned_frame_lists: std.ArrayList([][]const u8) = .empty;
                defer {
                    for (owned_frame_lists.items) |fl| a.free(fl);
                    owned_frame_lists.deinit(a);
                }

                if (item_v == .object) {
                    if (item_v.object.get("parts")) |pv| {
                        if (pv != .array) {
                            sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"parts must be an array\",\"type\":\"invalid_request_error\"}}");
                            return;
                        }
                        for (pv.array.items) |pitem| {
                            if (pitem != .object) {
                                sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Each part must be an object\",\"type\":\"invalid_request_error\"}}");
                                return;
                            }
                            parseEmbedPartObject(a, pitem.object, &parts, &owned_bufs, &owned_frame_lists) catch {
                                sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid or unsupported multimodal content part\",\"type\":\"invalid_request_error\"}}");
                                return;
                            };
                        }
                    } else {
                        parseEmbedPartObject(a, item_v.object, &parts, &owned_bufs, &owned_frame_lists) catch {
                            sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid or unsupported multimodal content part\",\"type\":\"invalid_request_error\"}}");
                            return;
                        };
                    }
                } else {
                    for (item_v.array.items) |pitem| {
                        if (pitem != .object) {
                            sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Each part must be an object\",\"type\":\"invalid_request_error\"}}");
                            return;
                        }
                        parseEmbedPartObject(a, pitem.object, &parts, &owned_bufs, &owned_frame_lists) catch {
                            sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid or unsupported multimodal content part\",\"type\":\"invalid_request_error\"}}");
                            return;
                        };
                    }
                }
                er = eng.embedMultimodal(parts.items, prompt_name_opt, out_dim) catch |err| {
                    var eb: [192]u8 = undefined;
                    const emsg = std.fmt.bufPrint(&eb, "{{\"error\":{{\"message\":\"Multimodal embed failed: {s}\",\"type\":\"invalid_request_error\"}}}}", .{@errorName(err)}) catch "{\"error\":{\"message\":\"Multimodal embed failed\",\"type\":\"invalid_request_error\"}}";
                    sendHttpJson(a, cli, "400 Bad Request", emsg);
                    return;
                };
            },
            else => {
                sendHttpJson(a, cli, "400 Bad Request", "{\"error\":{\"message\":\"Invalid input item type\",\"type\":\"invalid_request_error\"}}");
                return;
            },
        }
        defer a.free(er.embedding);
        total_toks += er.prompt_tokens;

        var ib: [64]u8 = undefined;
        const pfx = std.fmt.bufPrint(&ib, "{{\"object\":\"embedding\",\"index\":{d},\"embedding\":[", .{idx}) catch unreachable;
        try resp.appendSlice(a, pfx);
        for (er.embedding, 0..) |fv, fi| {
            if (fi > 0) try resp.append(a, ',');
            var fb: [32]u8 = undefined;
            const fs = std.fmt.bufPrint(&fb, "{d:.7}", .{fv}) catch "0";
            try resp.appendSlice(a, fs);
        }
        try resp.appendSlice(a, "]}");
    }
    var ub: [128]u8 = undefined;
    const tail = std.fmt.bufPrint(&ub, "],\"model\":\"embeddinggemma-2\",\"usage\":{{\"prompt_tokens\":{d},\"total_tokens\":{d}}}}}", .{
        total_toks, total_toks,
    }) catch "]}";
    try resp.appendSlice(a, tail);
    sendHttpJson(a, cli, "200 OK", resp.items);
}

/// Pure-Zig OpenAI `/v1/embeddings` server for `google/embeddinggemma-2` (`0%` GPU, Zen 5 AVX-512 VNNI).
pub fn serveEmbeddings(
    a: std.mem.Allocator,
    freq: i64,
    xdna_path: [*:0]const u8,
    host: []const u8,
    port: u16,
) !void {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const eng = try embedding_gemma2.EmbeddingGemma2Engine.init(a, freq, xdna_path);
    defer eng.deinit();

    var wsa: ws.WSAData = undefined;
    if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketFailed;
    defer _ = ws.closesocket(srv);

    const yes: c_int = 1;
    _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, @ptrCast(&yes), @sizeOf(c_int));

    var addr = ws.SockAddrIn{
        .sin_family = ws.AF_INET,
        .sin_port = ws.htons(port),
        .sin_addr = parseIpv4(host),
    };
    if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (sockListen(srv, 16) != 0) return error.ListenFailed;

    logf("[trihelix] EmbeddingGemma-2 OpenAI server listening on http://{s}:{d} (POST /v1/embeddings, dim=768, 0% GPU)\n", .{
        host, port,
    });

    while (true) {
        eng.setIdle(true);
        const cli = sockAccept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        eng.setIdle(false);
        handleEmbedConn(a, eng, cli) catch |err| {
            logf("[serve-embed] transient request error: {s}\n", .{@errorName(err)});
        };
    }
}

test "parseContentLengthStrict and loopback readHttpRequest framing reject truncated and oversized bodies" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(@as(?usize, null), try parseContentLengthStrict("POST /v1/systemone HTTP/1.1\r\nHost: localhost"));
    try std.testing.expectEqual(@as(?usize, 42), try parseContentLengthStrict("POST /v1/systemone HTTP/1.1\r\ncontent-length:  42 "));
    try std.testing.expectError(error.InvalidContentLength, parseContentLengthStrict("POST / HTTP/1.1\r\nContent-Length: abc"));
    try std.testing.expectError(error.InvalidContentLength, parseContentLengthStrict("POST / HTTP/1.1\r\nContent-Length:   "));

    if (comptime !hrx.is_supported) return;
    var wsa: ws.WSAData = undefined;
    try std.testing.expectEqual(@as(i32, 0), ws.WSAStartup(0x0202, &wsa));
    defer _ = ws.WSACleanup();

    const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    try std.testing.expect(srv != ws.INVALID_SOCKET);
    defer _ = ws.closesocket(srv);

    var bind_addr = ws.SockAddrIn{
        .sin_family = @intCast(ws.AF_INET),
        .sin_port = 0,
        .sin_addr = .{ 127, 0, 0, 1 },
    };
    try std.testing.expectEqual(@as(i32, 0), sockBind(srv, &bind_addr, @sizeOf(ws.SockAddrIn)));
    var bound_addr: ws.SockAddrIn = undefined;
    var bound_len: i32 = @sizeOf(ws.SockAddrIn);
    const gsn = if (comptime hrx.is_windows) ws.getsockname(srv, &bound_addr, &bound_len) else ws.getsocknameWrap(srv, &bound_addr, &bound_len);
    try std.testing.expectEqual(@as(i32, 0), gsn);
    try std.testing.expectEqual(@as(i32, 0), sockListen(srv, 8));

    // Helper to connect a client, send payload, accept peer, and return peer
    const connectPair = struct {
        fn sendAndAccept(s_srv: ws.SOCKET, baddr: *const ws.SockAddrIn, payload: []const u8, half_close: bool) !struct { cli: ws.SOCKET, peer: ws.SOCKET } {
            const c = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
            try std.testing.expect(c != ws.INVALID_SOCKET);
            const cr = if (comptime hrx.is_windows) ws.connect(c, baddr, @sizeOf(ws.SockAddrIn)) else ws.connectWrap(c, baddr, @sizeOf(ws.SockAddrIn));
            try std.testing.expectEqual(@as(i32, 0), cr);
            const p = sockAccept(s_srv, null, null);
            try std.testing.expect(p != ws.INVALID_SOCKET);
            setSocketRecvTimeoutMs(p, 5_000);
            try std.testing.expect(sendAll(c, payload));
            if (half_close) sockShutdownWrite(c);
            return .{ .cli = c, .peer = p };
        }
    };

    // 1. Exact Content-Length slices trailing bytes cleanly
    {
        const pair = try connectPair.sendAndAccept(srv, &bound_addr, "POST /v1/systemone?v=1 HTTP/1.1\r\nContent-Length: 5\r\n\r\nhelloEXTRA", true);
        defer _ = ws.closesocket(pair.cli);
        defer _ = ws.closesocket(pair.peer);
        var req = readHttpRequest(a, pair.peer).?;
        defer req.deinit(a);
        try std.testing.expectEqualStrings("POST", req.method);
        try std.testing.expectEqualStrings("/v1/systemone", req.path);
        try std.testing.expectEqualStrings("hello", req.body);
    }

    // 2. Truncated Content-Length returns 400 Bad Request
    {
        const pair = try connectPair.sendAndAccept(srv, &bound_addr, "POST /v1/systemone HTTP/1.1\r\nContent-Length: 10\r\n\r\nhello", true);
        defer _ = ws.closesocket(pair.cli);
        defer _ = ws.closesocket(pair.peer);
        try std.testing.expect(readHttpRequest(a, pair.peer) == null);
        var rbuf: [256]u8 = undefined;
        const rn = sockRecv(pair.cli, &rbuf, rbuf.len, 0);
        try std.testing.expect(rn > 0);
        try std.testing.expect(std.mem.indexOf(u8, rbuf[0..@intCast(rn)], "400 Bad Request") != null);
    }

    // 3. Oversized Content-Length (>16 MiB) returns 413 Payload Too Large
    {
        const pair = try connectPair.sendAndAccept(srv, &bound_addr, "POST /v1/systemone HTTP/1.1\r\nContent-Length: 20000000\r\n\r\n", false);
        defer _ = ws.closesocket(pair.cli);
        defer _ = ws.closesocket(pair.peer);
        try std.testing.expect(readHttpRequest(a, pair.peer) == null);
        var rbuf: [256]u8 = undefined;
        const rn = sockRecv(pair.cli, &rbuf, rbuf.len, 0);
        try std.testing.expect(rn > 0);
        try std.testing.expect(std.mem.indexOf(u8, rbuf[0..@intCast(rn)], "413 Payload Too Large") != null);
    }
}
