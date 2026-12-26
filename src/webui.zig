//! `webui` — Pure-Zig Embedded Custom-Themed WebUI Control Plane & Studio (`trihelix web`).
//!
//! Serves `@embedFile` HTML/CSS/JS/SVG assets with zero external runtime dependencies,
//! exposes the JSON REST API for catalog/HF downloads,
//! `.xdna` inspection, `trihelix serve*` lifecycle management, and SSE/JSON inference proxying.

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");
const model_hub = @import("model_hub.zig");
const process_mgr = @import("process_mgr.zig");

const INDEX_HTML = @embedFile("webui_assets/index.html");
const APP_CSS = @embedFile("webui_assets/app.css");
const APP_JS = @embedFile("webui_assets/app.js");
const LOGO_SVG = @embedFile("webui_assets/trihelix-logo.svg");

pub const WEBUI_VERSION = "1.0.0";
pub const DEFAULT_WEB_PORT: u16 = 8090;
pub const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
pub const SOCKET_RECV_TIMEOUT_MS: u32 = 30_000;

// =============================================================================
// Cross-Platform Socket Layer (WinSock2 / POSIX)
// =============================================================================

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

    pub const FdSet = extern struct {
        fd_count: u32,
        fd_array: [64]SOCKET,
    };

    pub const TimeVal = extern struct {
        tv_sec: i32,
        tv_usec: i32,
    };

    pub extern "ws2_32" fn WSAStartup(wVersionRequested: u16, lpWSAData: *WSAData) callconv(.winapi) i32;
    pub extern "ws2_32" fn WSACleanup() callconv(.winapi) i32;
    pub extern "ws2_32" fn socket(af: i32, sock_type: i32, protocol: i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn setsockopt(s: SOCKET, level: i32, optname: i32, optval: [*]const u8, optlen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn bind(s: SOCKET, addr: *const SockAddrIn, namelen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn listen(s: SOCKET, backlog: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn accept(s: SOCKET, addr: ?*SockAddrIn, addrlen: ?*i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn getsockname(s: SOCKET, addr: *SockAddrIn, namelen: *i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn recv(s: SOCKET, buf: [*]u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn send(s: SOCKET, buf: [*]const u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn closesocket(s: SOCKET) callconv(.winapi) i32;
    pub extern "ws2_32" fn shutdown(s: SOCKET, how: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn htons(hostshort: u16) callconv(.winapi) u16;
    pub extern "ws2_32" fn select(nfds: i32, readfds: ?*FdSet, writefds: ?*anyopaque, exceptfds: ?*anyopaque, timeout: ?*const TimeVal) callconv(.winapi) i32;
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
    pub const MSG_NOSIGNAL: i32 = 0x4000;

    pub const TimeVal = extern struct {
        tv_sec: i64,
        tv_usec: i64,
    };

    pub const PollFd = extern struct {
        fd: c_int,
        events: i16,
        revents: i16,
    };
    pub const POLLIN: i16 = 0x0001;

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
    extern "c" fn getsockname(s: c_int, addr: *SockAddrIn, addrlen: *u32) c_int;
    extern "c" fn recv(s: c_int, buf: [*]u8, len: usize, flags: c_int) isize;
    extern "c" fn send(s: c_int, buf: [*]const u8, len: usize, flags: c_int) isize;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn shutdown(s: c_int, how: c_int) c_int;
    extern "c" fn poll(fds: [*]PollFd, nfds: c_ulong, timeout: c_int) c_int;
    extern "c" fn signal(sig: c_int, handler: usize) usize;

    pub fn WSAStartup(_: u16, _: *WSAData) i32 {
        _ = signal(13, 1); // Ignore SIGPIPE so dropped SSE clients never kill the server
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
    pub fn shutdownBoth(s: SOCKET) void {
        _ = shutdown(@intCast(s), 2);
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
fn sockAccept(s: ws.SOCKET) ws.SOCKET {
    return if (comptime hrx.is_windows) ws.accept(s, null, null) else ws.acceptWrap(s, null, null);
}
fn sockRecv(s: ws.SOCKET, buf: [*]u8, len: i32, flags: i32) i32 {
    return if (comptime hrx.is_windows) ws.recv(s, buf, len, flags) else ws.recvWrap(s, buf, len, flags);
}
fn sockSend(s: ws.SOCKET, buf: [*]const u8, len: i32, flags: i32) i32 {
    return if (comptime hrx.is_windows) ws.send(s, buf, len, flags) else ws.sendWrap(s, buf, len, flags);
}
fn sockGetSockName(s: ws.SOCKET, addr: *ws.SockAddrIn, namelen: *i32) i32 {
    return if (comptime hrx.is_windows) ws.getsockname(s, addr, namelen) else ws.getsocknameWrap(s, addr, namelen);
}
fn sockShutdownBoth(s: ws.SOCKET) void {
    if (comptime hrx.is_windows) {
        _ = ws.shutdown(s, 2);
    } else if (comptime hrx.is_linux) {
        ws.shutdownBoth(s);
    }
}

fn waitReadableMs(s: ws.SOCKET, timeout_ms: i32) bool {
    if (comptime hrx.is_windows) {
        var fds = ws.FdSet{ .fd_count = 1, .fd_array = @splat(0) };
        fds.fd_array[0] = s;
        var tv = ws.TimeVal{
            .tv_sec = @divTrunc(timeout_ms, 1000),
            .tv_usec = @rem(timeout_ms, 1000) * 1000,
        };
        return ws.select(0, &fds, null, null, &tv) > 0;
    } else if (comptime hrx.is_linux) {
        var pfd = [1]ws.PollFd{.{ .fd = s, .events = ws.POLLIN, .revents = 0 }};
        const r = ws.poll(&pfd, 1, timeout_ms);
        return r > 0 and (pfd[0].revents & ws.POLLIN) != 0;
    }
    return false;
}

fn setSocketRecvTimeoutMs(sock: ws.SOCKET, timeout_ms: u32) void {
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

fn parseIpv4(host: []const u8) [4]u8 {
    if (host.len == 0 or std.mem.eql(u8, host, "localhost")) return .{ 127, 0, 0, 1 };
    if (std.mem.eql(u8, host, "0.0.0.0") or std.mem.eql(u8, host, "*")) return .{ 0, 0, 0, 0 };
    var out: [4]u8 = .{ 127, 0, 0, 1 };
    var it = std.mem.splitScalar(u8, host, '.');
    var idx: usize = 0;
    while (it.next()) |seg| {
        if (idx >= 4) return .{ 127, 0, 0, 1 };
        out[idx] = std.fmt.parseInt(u8, seg, 10) catch return .{ 127, 0, 0, 1 };
        idx += 1;
    }
    return if (idx == 4) out else .{ 127, 0, 0, 1 };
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

// =============================================================================
// JSON & Origin Helpers
// =============================================================================

fn appendJsonStr(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    var ub: [6]u8 = undefined;
                    const us = std.fmt.bufPrint(&ub, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(allocator, us);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn appendJsonOptStr(allocator: std.mem.Allocator, out: *std.ArrayList(u8), opt: ?[]const u8) !void {
    if (opt) |s| {
        try appendJsonStr(allocator, out, s);
    } else {
        try out.appendSlice(allocator, "null");
    }
}

pub fn isAllowedLoopbackOrigin(origin: []const u8) bool {
    if (origin.len == 0) return false;
    const uri = std.Uri.parse(origin) catch return false;
    if (!std.ascii.eqlIgnoreCase(uri.scheme, "http") and !std.ascii.eqlIgnoreCase(uri.scheme, "https")) {
        return false;
    }
    const host_comp = uri.host orelse return false;
    var hbuf: [256]u8 = undefined;
    const host_raw = host_comp.toRaw(&hbuf) catch return false;
    return std.ascii.eqlIgnoreCase(host_raw, "127.0.0.1") or
        std.ascii.eqlIgnoreCase(host_raw, "localhost") or
        std.mem.eql(u8, host_raw, "::1") or
        std.mem.eql(u8, host_raw, "[::1]");
}

pub fn isLoopbackBindHost(host: []const u8) bool {
    return std.ascii.eqlIgnoreCase(host, "127.0.0.1") or
        std.ascii.eqlIgnoreCase(host, "localhost") or
        std.mem.eql(u8, host, "::1") or
        std.mem.eql(u8, host, "[::1]");
}

// =============================================================================
// HTTP/1.1 Request Parser
// =============================================================================

const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    query: []const u8,
    origin: ?[]const u8,
    sec_fetch_site: ?[]const u8,
    body: []const u8,
    raw_buf: []u8,

    fn deinit(self: *HttpRequest, allocator: std.mem.Allocator) void {
        allocator.free(self.raw_buf);
    }
};

fn splitRequestTarget(target: []const u8) struct { path: []const u8, query: []const u8 } {
    if (std.mem.indexOfScalar(u8, target, '?')) |q| {
        return .{ .path = target[0..q], .query = target[q + 1 ..] };
    }
    return .{ .path = target, .query = "" };
}

fn findHeaderValue(headers: []const u8, target_name: []const u8) ?[]const u8 {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    _ = it.next(); // request line
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, target_name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

fn parseContentLengthStrict(headers: []const u8) !?usize {
    var found: ?usize = null;
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    _ = it.next();
    while (it.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (!std.ascii.eqlIgnoreCase(name, "content-length")) continue;
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (val.len == 0) return error.InvalidContentLength;
        const parsed = std.fmt.parseInt(usize, val, 10) catch return error.InvalidContentLength;
        if (found != null and found.? != parsed) return error.InvalidContentLength;
        found = parsed;
    }
    return found;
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

fn sendRawResponse(
    sock: ws.SOCKET,
    status: []const u8,
    content_type: []const u8,
    body: []const u8,
    allowed_origin: ?[]const u8,
    extra_headers: []const u8,
) void {
    var hbuf: [2048]u8 = undefined;
    var w: std.Io.Writer = .fixed(&hbuf);
    w.print("HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n", .{
        status, content_type, body.len,
    }) catch return;
    if (allowed_origin) |org| {
        w.print("Access-Control-Allow-Origin: {s}\r\nVary: Origin\r\n", .{org}) catch return;
    }
    if (extra_headers.len > 0) {
        w.writeAll(extra_headers) catch return;
    }
    w.writeAll("\r\n") catch return;
    if (!sendAll(sock, w.buffered())) return;
    if (body.len > 0) _ = sendAll(sock, body);
}

fn sendJsonError(
    allocator: std.mem.Allocator,
    sock: ws.SOCKET,
    status: []const u8,
    err_type: []const u8,
    message: []const u8,
    allowed_origin: ?[]const u8,
) void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    out.appendSlice(allocator, "{\"error\":{\"message\":") catch {
        sendRawResponse(sock, status, "application/json; charset=utf-8", "{\"error\":{\"message\":\"internal error\"}}", allowed_origin, "");
        return;
    };
    appendJsonStr(allocator, &out, message) catch return;
    out.appendSlice(allocator, ",\"type\":") catch return;
    appendJsonStr(allocator, &out, err_type) catch return;
    out.appendSlice(allocator, "}}") catch return;
    sendRawResponse(sock, status, "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
}

fn readHttpRequest(allocator: std.mem.Allocator, sock: ws.SOCKET) ?HttpRequest {
    var buf: std.ArrayList(u8) = .empty;
    var transferred = false;
    defer if (!transferred) buf.deinit(allocator);

    var tmp: [4096]u8 = undefined;
    var hdr_end_opt: ?usize = null;
    while (buf.items.len < MAX_HTTP_HEADER_BYTES) {
        const n = sockRecv(sock, &tmp, tmp.len, 0);
        if (n <= 0) return null;
        buf.appendSlice(allocator, tmp[0..@intCast(n)]) catch return null;
        if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |idx| {
            hdr_end_opt = idx;
            break;
        }
    }
    const hdr_end = hdr_end_opt orelse {
        sendJsonError(allocator, sock, "431 Request Header Fields Too Large", "invalid_request_error", "HTTP headers exceed 64 KiB limit", null);
        return null;
    };

    const hdrs = buf.items[0..hdr_end];
    const req_line_end = std.mem.indexOf(u8, hdrs, "\r\n") orelse hdrs.len;
    const req_line = hdrs[0..req_line_end];

    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_raw = parts.next() orelse {
        sendJsonError(allocator, sock, "400 Bad Request", "invalid_request_error", "Malformed HTTP request line", null);
        return null;
    };
    const target_raw = parts.next() orelse {
        sendJsonError(allocator, sock, "400 Bad Request", "invalid_request_error", "Missing HTTP request target", null);
        return null;
    };

    const content_len = (parseContentLengthStrict(hdrs) catch {
        sendJsonError(allocator, sock, "400 Bad Request", "invalid_request_error", "Invalid Content-Length header", null);
        return null;
    }) orelse 0;

    if (content_len > MAX_HTTP_BODY_BYTES) {
        sendJsonError(allocator, sock, "413 Payload Too Large", "invalid_request_error", "Request body exceeds 16 MiB limit", null);
        return null;
    }

    const split_t = splitRequestTarget(target_raw);
    const path_raw = split_t.path;
    const query_raw = split_t.query;
    const method_off = @intFromPtr(method_raw.ptr) - @intFromPtr(buf.items.ptr);
    const method_len = method_raw.len;
    const path_off = @intFromPtr(path_raw.ptr) - @intFromPtr(buf.items.ptr);
    const path_len = path_raw.len;
    const query_off = if (query_raw.len > 0) @intFromPtr(query_raw.ptr) - @intFromPtr(buf.items.ptr) else 0;
    const query_len = query_raw.len;

    var origin_range: ?struct { off: usize, len: usize } = null;
    if (findHeaderValue(hdrs, "origin")) |org| {
        origin_range = .{ .off = @intFromPtr(org.ptr) - @intFromPtr(buf.items.ptr), .len = org.len };
    }
    var sfs_range: ?struct { off: usize, len: usize } = null;
    if (findHeaderValue(hdrs, "sec-fetch-site")) |sfs| {
        sfs_range = .{ .off = @intFromPtr(sfs.ptr) - @intFromPtr(buf.items.ptr), .len = sfs.len };
    }

    const body_start = hdr_end + 4;
    const total_needed = body_start + content_len;
    buf.ensureTotalCapacity(allocator, total_needed) catch return null;
    while (buf.items.len < total_needed) {
        const n = sockRecv(sock, &tmp, tmp.len, 0);
        if (n <= 0) {
            sendJsonError(allocator, sock, "400 Bad Request", "invalid_request_error", "Truncated HTTP request body", null);
            return null;
        }
        buf.appendSlice(allocator, tmp[0..@intCast(n)]) catch return null;
    }

    const raw_owned = buf.toOwnedSlice(allocator) catch return null;
    transferred = true;
    return .{
        .method = raw_owned[method_off .. method_off + method_len],
        .path = raw_owned[path_off .. path_off + path_len],
        .query = if (query_len > 0) raw_owned[query_off .. query_off + query_len] else "",
        .origin = if (origin_range) |r| raw_owned[r.off .. r.off + r.len] else null,
        .sec_fetch_site = if (sfs_range) |r| raw_owned[r.off .. r.off + r.len] else null,
        .body = raw_owned[body_start..total_needed],
        .raw_buf = raw_owned,
    };
}

// =============================================================================
// Unified Async Download Job Tracker
// =============================================================================

pub const DownloadSource = enum {
    catalog,
    hf,
    url,
};

pub const DownloadJobRequest = struct {
    source: DownloadSource,
    id_or_repo: []const u8,
    url: []const u8,
    filename: ?[]const u8,
    rev: []const u8,
    prefer_prebuilt: bool,
    models_dir: []const u8,
};

const DownloadRecord = struct {
    id: u64,
    label: []u8,
    source: DownloadSource,
    id_or_repo: []u8,
    url: []u8,
    filename: ?[]u8,
    rev: []u8,
    prefer_prebuilt: bool,
    models_dir: []u8,
    state: process_mgr.JobState = .queued,
    bytes_done: u64 = 0,
    bytes_total: ?u64 = null,
    pct: ?u8 = null,
    detail: ?[]u8 = null,
    output_path: ?[]u8 = null,
    error_msg: ?[]u8 = null,
    ring: process_mgr.LogRing,
    worker: ?std.Thread = null,
    joined: bool = false,

    fn deinit(self: *DownloadRecord, allocator: std.mem.Allocator) void {
        if (self.worker) |w| {
            if (!self.joined) w.join();
        }
        allocator.free(self.label);
        allocator.free(self.id_or_repo);
        allocator.free(self.url);
        if (self.filename) |f| allocator.free(f);
        allocator.free(self.rev);
        allocator.free(self.models_dir);
        if (self.detail) |d| allocator.free(d);
        if (self.output_path) |o| allocator.free(o);
        if (self.error_msg) |e| allocator.free(e);
        self.ring.deinit();
    }
};

const JobTracker = struct {
    pub const MAX_RETAINED_DOWNLOADS: usize = 32;

    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    next_id: u64 = 1,
    downloads: std.ArrayList(*DownloadRecord) = .empty,

    fn init(allocator: std.mem.Allocator, io: std.Io) JobTracker {
        return .{
            .allocator = allocator,
            .io = io,
        };
    }

    fn deinit(self: *JobTracker) void {
        self.mu.lockUncancelable(self.io);
        const dl_list = self.downloads.toOwnedSlice(self.allocator) catch &.{};
        self.mu.unlock(self.io);

        for (dl_list) |rec| {
            if (rec.worker) |w| {
                if (!rec.joined) {
                    w.join();
                    rec.joined = true;
                }
            }
            rec.deinit(self.allocator);
            self.allocator.destroy(rec);
        }
        if (dl_list.len > 0) self.allocator.free(dl_list);
    }

    fn trimFinishedDownloadsLocked(self: *JobTracker) void {
        while (self.downloads.items.len > MAX_RETAINED_DOWNLOADS) {
            var rm_idx: ?usize = null;
            for (self.downloads.items, 0..) |rec, idx| {
                if (rec.state == .succeeded or rec.state == .failed) {
                    rm_idx = idx;
                    break;
                }
            }
            const idx = rm_idx orelse break;
            const rec = self.downloads.orderedRemove(idx);
            rec.deinit(self.allocator);
            self.allocator.destroy(rec);
        }
    }

    fn startDownload(self: *JobTracker, req: DownloadJobRequest) !u64 {
        // Validate inputs upfront so malformed requests fail synchronously with 400
        switch (req.source) {
            .catalog => {
                const entry = model_hub.findCatalogEntry(req.id_or_repo) orelse return error.UnknownCatalogModel;
                if (entry.bf16_repo == null and entry.prebuilt_repo == null and entry.prebuilt_url == null) {
                    return error.NoDownloadSourceInCatalog;
                }
            },
            .hf => {
                try model_hub.validateRepoId(req.id_or_repo);
                if (req.rev.len > 0) try model_hub.validateSafeRelativePath(req.rev);
            },
            .url => {
                try model_hub.validateHttpUrl(req.url);
                if (req.filename) |fnm| {
                    if (fnm.len > 0) try model_hub.validateSafeRelativePath(fnm);
                }
            },
        }
        try model_hub.ensureDir(self.io, req.models_dir);

        const label_src = switch (req.source) {
            .catalog, .hf => req.id_or_repo,
            .url => req.filename orelse req.url,
        };

        const rec = try self.allocator.create(DownloadRecord);
        errdefer self.allocator.destroy(rec);

        const label_dup = try self.allocator.dupe(u8, label_src);
        errdefer self.allocator.free(label_dup);
        const repo_dup = try self.allocator.dupe(u8, req.id_or_repo);
        errdefer self.allocator.free(repo_dup);
        const url_dup = try self.allocator.dupe(u8, req.url);
        errdefer self.allocator.free(url_dup);
        const fn_dup: ?[]u8 = if (req.filename) |f| (if (f.len > 0) try self.allocator.dupe(u8, f) else null) else null;
        errdefer if (fn_dup) |f| self.allocator.free(f);
        const rev_dup = try self.allocator.dupe(u8, if (req.rev.len > 0) req.rev else "main");
        errdefer self.allocator.free(rev_dup);
        const mdir_dup = try self.allocator.dupe(u8, req.models_dir);
        errdefer self.allocator.free(mdir_dup);

        self.mu.lockUncancelable(self.io);
        const pub_id = self.next_id;
        self.next_id += 1;
        rec.* = .{
            .id = pub_id,
            .label = label_dup,
            .source = req.source,
            .id_or_repo = repo_dup,
            .url = url_dup,
            .filename = fn_dup,
            .rev = rev_dup,
            .prefer_prebuilt = req.prefer_prebuilt,
            .models_dir = mdir_dup,
            .ring = process_mgr.LogRing.init(self.allocator, self.io),
        };
        try self.downloads.append(self.allocator, rec);
        self.trimFinishedDownloadsLocked();
        self.mu.unlock(self.io);

        rec.worker = std.Thread.spawn(.{}, downloadWorkerFn, .{ self, rec }) catch |err| {
            self.mu.lockUncancelable(self.io);
            rec.state = .failed;
            rec.error_msg = self.allocator.dupe(u8, @errorName(err)) catch null;
            self.mu.unlock(self.io);
            return err;
        };

        return pub_id;
    }

    const DlProgCtx = struct {
        tracker: *JobTracker,
        rec: *DownloadRecord,
    };

    fn onDownloadProgress(raw: ?*anyopaque, info: model_hub.ProgressInfo) void {
        const ctx: *DlProgCtx = @ptrCast(@alignCast(raw orelse return));
        const self = ctx.tracker;
        const rec = ctx.rec;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        rec.bytes_done = info.bytes_done;
        rec.bytes_total = info.bytes_total;
        if (info.bytes_total) |tot| {
            if (tot > 0) {
                const raw_pct = (info.bytes_done * 100) / tot;
                rec.pct = @intCast(@min(raw_pct, 100));
            }
        }
        var dbuf: [256]u8 = undefined;
        const det = std.fmt.bufPrint(&dbuf, "{s} ({d}/{d})", .{
            info.current_file,
            info.files_done + 1,
            @max(info.files_total, 1),
        }) catch info.current_file;
        if (rec.detail) |old| self.allocator.free(old);
        rec.detail = self.allocator.dupe(u8, det) catch null;
    }

    fn downloadWorkerFn(self: *JobTracker, rec: *DownloadRecord) void {
        self.mu.lockUncancelable(self.io);
        rec.state = .running;
        self.mu.unlock(self.io);

        rec.ring.pushLine("starting download...");
        var pctx = DlProgCtx{ .tracker = self, .rec = rec };

        const res_or_err = switch (rec.source) {
            .catalog => model_hub.downloadCatalogModel(
                self.allocator,
                self.io,
                rec.id_or_repo,
                rec.models_dir,
                rec.prefer_prebuilt,
                onDownloadProgress,
                &pctx,
            ),
            .hf => model_hub.downloadHfRepo(
                self.allocator,
                self.io,
                rec.id_or_repo,
                rec.models_dir,
                rec.rev,
                .auto,
                onDownloadProgress,
                &pctx,
            ),
            .url => model_hub.downloadDirectUrl(
                self.allocator,
                self.io,
                rec.url,
                rec.models_dir,
                rec.filename,
                null,
                onDownloadProgress,
                &pctx,
            ),
        };

        if (res_or_err) |res_val| {
            var res = res_val;
            defer res.deinit(self.allocator);

            var msg_buf: [256]u8 = undefined;
            const log_line = std.fmt.bufPrint(&msg_buf, "completed {d} file(s), {d} bytes (sha256={})", .{
                res.files_downloaded, res.bytes_downloaded, res.sha256_verified,
            }) catch "completed";
            rec.ring.pushLine(log_line);

            self.mu.lockUncancelable(self.io);
            rec.state = .succeeded;
            rec.bytes_done = res.bytes_downloaded;
            rec.bytes_total = res.bytes_downloaded;
            rec.pct = 100;
            if (rec.output_path) |old| self.allocator.free(old);
            rec.output_path = self.allocator.dupe(u8, res.output_path) catch null;
            self.mu.unlock(self.io);
        } else |err| {
            const ename = @errorName(err);
            rec.ring.pushLine(ename);
            self.mu.lockUncancelable(self.io);
            rec.state = .failed;
            if (rec.error_msg) |old| self.allocator.free(old);
            rec.error_msg = self.allocator.dupe(u8, ename) catch null;
            self.mu.unlock(self.io);
        }
    }

    fn activeCount(self: *JobTracker) !usize {
        var cnt: usize = 0;
        self.mu.lockUncancelable(self.io);
        for (self.downloads.items) |d| {
            if (d.state == .queued or d.state == .running) cnt += 1;
        }
        self.mu.unlock(self.io);
        return cnt;
    }

    const JobSnapshotJson = struct {
        id: u64,
        json: []u8,
    };

    fn formatJobsJson(self: *JobTracker, allocator: std.mem.Allocator) ![]u8 {
        var items: std.ArrayList(JobSnapshotJson) = .empty;
        defer {
            for (items.items) |it| allocator.free(it.json);
            items.deinit(allocator);
        }

        self.mu.lockUncancelable(self.io);
        {
            errdefer self.mu.unlock(self.io);

            for (self.downloads.items) |rec| {
                const logs = try rec.ring.snapshot(allocator, 30);
                defer process_mgr.LogRing.freeSnapshot(allocator, logs);

                var obj: std.ArrayList(u8) = .empty;
                errdefer obj.deinit(allocator);

                var nbuf: [256]u8 = undefined;
                const head = std.fmt.bufPrint(&nbuf, "{{\"id\":{d},\"kind\":\"download\",\"state\":\"{s}\",\"bytes_done\":{d}", .{
                    rec.id, rec.state.label(), rec.bytes_done,
                }) catch unreachable;
                try obj.appendSlice(allocator, head);

                try obj.appendSlice(allocator, ",\"label\":");
                try appendJsonStr(allocator, &obj, rec.label);
                if (rec.pct) |p| {
                    var pb: [32]u8 = undefined;
                    try obj.appendSlice(allocator, std.fmt.bufPrint(&pb, ",\"pct\":{d}", .{p}) catch unreachable);
                } else {
                    try obj.appendSlice(allocator, ",\"pct\":null");
                }
                if (rec.bytes_total) |bt| {
                    var bb: [48]u8 = undefined;
                    try obj.appendSlice(allocator, std.fmt.bufPrint(&bb, ",\"bytes_total\":{d}", .{bt}) catch unreachable);
                } else {
                    try obj.appendSlice(allocator, ",\"bytes_total\":null");
                }
                try obj.appendSlice(allocator, ",\"detail\":");
                try appendJsonOptStr(allocator, &obj, rec.detail);
                try obj.appendSlice(allocator, ",\"output_path\":");
                try appendJsonOptStr(allocator, &obj, rec.output_path);
                try obj.appendSlice(allocator, ",\"error\":");
                try appendJsonOptStr(allocator, &obj, rec.error_msg);
                try obj.appendSlice(allocator, ",\"logs\":[");
                for (logs, 0..) |line, li| {
                    if (li > 0) try obj.append(allocator, ',');
                    try appendJsonStr(allocator, &obj, line);
                }
                try obj.appendSlice(allocator, "]}");

                const json_slice = try obj.toOwnedSlice(allocator);
                errdefer allocator.free(json_slice);
                try items.append(allocator, .{
                    .id = rec.id,
                    .json = json_slice,
                });
            }
        }
        self.mu.unlock(self.io);

        // Unified chronological timeline: newest first (descending by monotonic job id).
        std.sort.pdq(JobSnapshotJson, items.items, {}, struct {
            fn lessThan(_: void, a: JobSnapshotJson, b: JobSnapshotJson) bool {
                return a.id > b.id;
            }
        }.lessThan);

        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        try out.append(allocator, '[');
        for (items.items, 0..) |it, idx| {
            if (idx > 0) try out.append(allocator, ',');
            try out.appendSlice(allocator, it.json);
        }
        try out.append(allocator, ']');
        return out.toOwnedSlice(allocator);
    }
};

// =============================================================================
// WebUiServer
// =============================================================================

pub const StartOptions = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = DEFAULT_WEB_PORT,
    models_dir: ?[]const u8 = null,
    kernels_dir: ?[]const u8 = null,
    kernels_b16_dir: ?[]const u8 = null,
};

pub const WebUiServer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    host: []u8,
    bound_port: u16,
    models_dir: []u8,
    kernels_dir: ?[]u8,
    kernels_b16_dir: ?[]u8,
    cascade3_npu_dir: ?[]u8,
    srv_sock: ws.SOCKET,
    winsock_started: bool,
    stop_flag: std.atomic.Value(bool) = .init(false),
    active_conns: std.atomic.Value(u32) = .init(0),
    accept_thr: ?std.Thread = null,
    jobs: JobTracker,
    server_mgr: process_mgr.ServerManager,
    probe_cache: process_mgr.ProbeSummary,

    pub fn start(allocator: std.mem.Allocator, io: std.Io, opts: StartOptions) !*WebUiServer {
        if (comptime !hrx.is_supported) return error.UnsupportedPlatform;

        var wsa: ws.WSAData = undefined;
        if (ws.WSAStartup(0x0202, &wsa) != 0) return error.WsaStartupFailed;
        errdefer _ = ws.WSACleanup();

        const srv = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
        if (srv == ws.INVALID_SOCKET) return error.SocketCreateFailed;
        errdefer _ = ws.closesocket(srv);

        const yes: i32 = 1;
        _ = sockSetOpt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, std.mem.asBytes(&yes).ptr, @sizeOf(i32));

        const host_in = if (opts.host.len == 0) "127.0.0.1" else opts.host;
        var addr = ws.SockAddrIn{
            .sin_family = @intCast(ws.AF_INET),
            .sin_port = ws.htons(opts.port),
            .sin_addr = parseIpv4(host_in),
        };
        if (sockBind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
        if (sockListen(srv, 64) != 0) return error.ListenFailed;

        var bound_addr: ws.SockAddrIn = undefined;
        var bound_len: i32 = @sizeOf(ws.SockAddrIn);
        if (sockGetSockName(srv, &bound_addr, &bound_len) != 0) return error.GetSockNameFailed;
        const actual_port = std.mem.bigToNative(u16, bound_addr.sin_port);

        const mdir = if (opts.models_dir) |m|
            try allocator.dupe(u8, m)
        else
            try model_hub.resolveModelsDir(allocator, io);
        errdefer allocator.free(mdir);
        model_hub.ensureDir(io, mdir) catch {};

        const kdir: ?[]u8 = if (opts.kernels_dir) |k|
            try allocator.dupe(u8, k)
        else
            try model_hub.discoverKernelsDir(allocator, io, mdir);
        errdefer if (kdir) |k| allocator.free(k);

        const kb16: ?[]u8 = if (opts.kernels_b16_dir) |k|
            try allocator.dupe(u8, k)
        else
            try model_hub.discoverKernelsB16Dir(allocator, io, mdir, kdir);
        errdefer if (kb16) |k| allocator.free(k);

        const kc3: ?[]u8 = try model_hub.discoverCascade3NpuDir(allocator, io, mdir, kdir);
        errdefer if (kc3) |k| allocator.free(k);

        const host_dup = try allocator.dupe(u8, host_in);
        errdefer allocator.free(host_dup);

        const self = try allocator.create(WebUiServer);
        errdefer allocator.destroy(self);

        self.* = .{
            .allocator = allocator,
            .io = io,
            .host = host_dup,
            .bound_port = actual_port,
            .models_dir = mdir,
            .kernels_dir = kdir,
            .kernels_b16_dir = kb16,
            .cascade3_npu_dir = kc3,
            .srv_sock = srv,
            .winsock_started = true,
            .jobs = JobTracker.init(allocator, io),
            .server_mgr = process_mgr.ServerManager.init(allocator, io),
            .probe_cache = process_mgr.probeSummary(io),
        };

        self.accept_thr = try std.Thread.spawn(.{}, acceptLoopFn, .{self});
        return self;
    }

    pub fn port(self: *const WebUiServer) u16 {
        return self.bound_port;
    }

    pub fn stop(self: *WebUiServer) void {
        self.stop_flag.store(true, .release);
        if (self.srv_sock != ws.INVALID_SOCKET) {
            sockShutdownBoth(self.srv_sock);
            _ = ws.closesocket(self.srv_sock);
            self.srv_sock = ws.INVALID_SOCKET;
        }
        if (self.accept_thr) |t| {
            t.join();
            self.accept_thr = null;
        }
        // Wait briefly for in-flight HTTP/SSE connection handlers to unwind cleanly.
        var wait_iters: usize = 0;
        while (self.active_conns.load(.acquire) > 0 and wait_iters < 200) : (wait_iters += 1) {
            self.io.sleep(.fromMilliseconds(10), .awake) catch {};
        }

        self.server_mgr.deinit();
        self.jobs.deinit();
        if (self.winsock_started) {
            _ = ws.WSACleanup();
            self.winsock_started = false;
        }
        self.allocator.free(self.host);
        self.allocator.free(self.models_dir);
        if (self.kernels_dir) |k| self.allocator.free(k);
        if (self.kernels_b16_dir) |k| self.allocator.free(k);
        if (self.cascade3_npu_dir) |k| self.allocator.free(k);
        self.allocator.destroy(self);
    }

    fn acceptLoopFn(self: *WebUiServer) void {
        while (!self.stop_flag.load(.acquire)) {
            if (!waitReadableMs(self.srv_sock, 100)) continue;
            if (self.stop_flag.load(.acquire)) break;
            const cli = sockAccept(self.srv_sock);
            if (cli == ws.INVALID_SOCKET) continue;

            _ = self.active_conns.fetchAdd(1, .acq_rel);
            const ConnCtx = struct {
                srv: *WebUiServer,
                cli: ws.SOCKET,
                fn run(c: @This()) void {
                    defer _ = c.srv.active_conns.fetchSub(1, .acq_rel);
                    c.srv.handleConnection(c.cli);
                }
            };
            const cctx = ConnCtx{ .srv = self, .cli = cli };
            if (std.Thread.spawn(.{}, ConnCtx.run, .{cctx})) |thr| {
                thr.detach();
            } else |_| {
                cctx.run();
            }
        }
    }

    fn handleConnection(self: *WebUiServer, cli: ws.SOCKET) void {
        defer _ = ws.closesocket(cli);
        const yes: i32 = 1;
        _ = sockSetOpt(cli, ws.IPPROTO_TCP, ws.TCP_NODELAY, std.mem.asBytes(&yes).ptr, @sizeOf(i32));
        setSocketRecvTimeoutMs(cli, SOCKET_RECV_TIMEOUT_MS);

        var req = readHttpRequest(self.allocator, cli) orelse return;
        defer req.deinit(self.allocator);

        // Enforce loopback-only Origin policy (no wildcard `*` on control plane!)
        var allowed_origin: ?[]const u8 = null;
        if (req.origin) |org| {
            if (!isAllowedLoopbackOrigin(org)) {
                sendJsonError(self.allocator, cli, "403 Forbidden", "forbidden", "Cross-origin request rejected; TriHelix WebUI allows loopback origins only", null);
                return;
            }
            allowed_origin = org;
        }
        if (req.sec_fetch_site) |sfs| {
            if (std.ascii.eqlIgnoreCase(sfs, "cross-site") and std.mem.startsWith(u8, req.path, "/api/")) {
                sendJsonError(self.allocator, cli, "403 Forbidden", "forbidden", "Cross-site control-plane request rejected", allowed_origin);
                return;
            }
        }

        if (std.mem.eql(u8, req.method, "OPTIONS")) {
            sendRawResponse(
                cli,
                "204 No Content",
                "text/plain; charset=utf-8",
                "",
                allowed_origin,
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n",
            );
            return;
        }

        // Static Embedded Assets
        const csp_hdr = "X-Frame-Options: DENY\r\nContent-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self' http://127.0.0.1:* http://localhost:*; object-src 'none'; base-uri 'none'; frame-ancestors 'none'\r\n";
        if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/") or std.mem.eql(u8, req.path, "/index.html"))) {
            sendRawResponse(cli, "200 OK", "text/html; charset=utf-8", INDEX_HTML, allowed_origin, csp_hdr);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/app.css")) {
            sendRawResponse(cli, "200 OK", "text/css; charset=utf-8", APP_CSS, allowed_origin, csp_hdr);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/app.js")) {
            sendRawResponse(cli, "200 OK", "application/javascript; charset=utf-8", APP_JS, allowed_origin, csp_hdr);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/assets/trihelix-logo.svg")) {
            sendRawResponse(cli, "200 OK", "image/svg+xml; charset=utf-8", LOGO_SVG, allowed_origin, csp_hdr);
            return;
        }

        // Health & REST API
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
            sendRawResponse(
                cli,
                "200 OK",
                "application/json; charset=utf-8",
                "{\"status\":\"ok\",\"engine\":\"trihelix-webui\",\"version\":\"" ++ WEBUI_VERSION ++ "\"}",
                allowed_origin,
                "Cache-Control: no-store\r\n",
            );
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/system")) {
            self.handleGetSystem(cli, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/catalog")) {
            self.handleGetCatalog(cli, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/models")) {
            self.handleGetModels(cli, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/jobs")) {
            self.handleGetJobs(cli, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/download")) {
            self.handlePostDownload(cli, req.body, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/inspect")) {
            self.handlePostInspect(cli, req.body, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/server/start")) {
            self.handlePostServerStart(cli, req.body, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/server/stop")) {
            self.handlePostServerStop(cli, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/server/logs")) {
            self.handleGetServerLogs(cli, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/chat")) {
            self.handlePostChat(cli, req.body, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/weather")) {
            self.handlePostWeather(cli, req.body, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/server/models")) {
            self.handleMusicProxy(cli, .GET, "/v1/models", "", allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/music/status")) {
            self.handleMusicProxy(cli, .GET, "/api/status", "", allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/music/history")) {
            self.handleMusicProxy(cli, .GET, "/api/history", "", allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/music/generate")) {
            self.handleMusicProxy(cli, .POST, "/api/generate", req.body, allowed_origin);
            return;
        }
        if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/music/audio")) {
            var up_buf: [256]u8 = undefined;
            const up = if (req.query.len > 0)
                (std.fmt.bufPrint(&up_buf, "/api/audio?{s}", .{req.query}) catch "/api/audio")
            else
                "/api/audio";
            self.handleMusicProxy(cli, .GET, up, "", allowed_origin);
            return;
        }

        sendJsonError(self.allocator, cli, "404 Not Found", "not_found", "Route not found", allowed_origin);
    }

    // -------------------------------------------------------------------------
    // Route Handlers
    // -------------------------------------------------------------------------

    fn handleGetSystem(self: *WebUiServer, cli: ws.SOCKET, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        const tri_bin = process_mgr.resolveBinary(a, self.io, .trihelix) catch null;
        defer if (tri_bin) |b| a.free(b);

        var st = self.server_mgr.getStatus(a) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Failed to read server status", allowed_origin);
            return;
        };
        defer st.deinit(a);

        const active_jobs = self.jobs.activeCount() catch 0;
        const arch_name = @tagName(builtin.cpu.arch);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        const build_ok = blk: {
            out.appendSlice(a, "{\"os\":") catch break :blk false;
            appendJsonStr(a, &out, self.probe_cache.os_name) catch break :blk false;
            out.appendSlice(a, ",\"arch\":") catch break :blk false;
            appendJsonStr(a, &out, arch_name) catch break :blk false;
            out.appendSlice(a, ",\"version\":") catch break :blk false;
            appendJsonStr(a, &out, WEBUI_VERSION) catch break :blk false;
            out.appendSlice(a, ",\"models_dir\":") catch break :blk false;
            appendJsonStr(a, &out, self.models_dir) catch break :blk false;
            out.appendSlice(a, ",\"kernels_dir\":") catch break :blk false;
            appendJsonOptStr(a, &out, self.kernels_dir) catch break :blk false;
            out.appendSlice(a, ",\"kernels_b16_dir\":") catch break :blk false;
            appendJsonOptStr(a, &out, self.kernels_b16_dir) catch break :blk false;
            out.appendSlice(a, ",\"cascade3_npu_dir\":") catch break :blk false;
            appendJsonOptStr(a, &out, self.cascade3_npu_dir) catch break :blk false;
            out.appendSlice(a, ",\"trihelix_bin\":") catch break :blk false;
            appendJsonOptStr(a, &out, tri_bin) catch break :blk false;

            var nb: [256]u8 = undefined;
            const npu_head = std.fmt.bufPrint(&nb, ",\"npu\":{{\"ok\":{},\"devices\":{d},\"cpu_threads\":{d}", .{
                self.probe_cache.npu_ok, self.probe_cache.npu_devices, self.probe_cache.cpu_threads,
            }) catch break :blk false;
            out.appendSlice(a, npu_head) catch break :blk false;
            out.appendSlice(a, ",\"abi\":") catch break :blk false;
            appendJsonStr(a, &out, self.probe_cache.abiSlice()) catch break :blk false;
            out.appendSlice(a, ",\"hint\":") catch break :blk false;
            appendJsonStr(a, &out, self.probe_cache.hintSlice()) catch break :blk false;

            const jobs_s = std.fmt.bufPrint(&nb, "}},\"jobs_active\":{d},\"server\":{{\"state\":\"{s}\"", .{
                active_jobs, st.state.label(),
            }) catch break :blk false;
            out.appendSlice(a, jobs_s) catch break :blk false;
            out.appendSlice(a, ",\"cmd\":") catch break :blk false;
            appendJsonOptStr(a, &out, st.serve_cmd) catch break :blk false;
            out.appendSlice(a, ",\"model\":") catch break :blk false;
            appendJsonOptStr(a, &out, st.model_path) catch break :blk false;
            out.appendSlice(a, ",\"host\":") catch break :blk false;
            appendJsonOptStr(a, &out, st.host) catch break :blk false;
            const srv_tail = std.fmt.bufPrint(&nb, ",\"port\":{d},\"health\":{},\"health_ok\":{}", .{
                st.port, st.health_ok, st.health_ok,
            }) catch break :blk false;
            out.appendSlice(a, srv_tail) catch break :blk false;
            if (st.pid) |pid| {
                const ps = std.fmt.bufPrint(&nb, ",\"pid\":{d}", .{pid}) catch break :blk false;
                out.appendSlice(a, ps) catch break :blk false;
            } else {
                out.appendSlice(a, ",\"pid\":null") catch break :blk false;
            }
            out.appendSlice(a, ",\"last_error\":") catch break :blk false;
            appendJsonOptStr(a, &out, st.last_error) catch break :blk false;
            out.appendSlice(a, "}}") catch break :blk false;
            break :blk true;
        };
        if (!build_ok) {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Out of memory", allowed_origin);
            return;
        }
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handleGetCatalog(self: *WebUiServer, cli: ws.SOCKET, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);

        out.append(a, '[') catch return;
        for (model_hub.OFFICIAL_CATALOG, 0..) |e, idx| {
            if (idx > 0) out.append(a, ',') catch return;
            out.appendSlice(a, "{\"id\":") catch return;
            appendJsonStr(a, &out, e.id) catch return;
            out.appendSlice(a, ",\"name\":") catch return;
            appendJsonStr(a, &out, e.name) catch return;
            out.appendSlice(a, ",\"family\":") catch return;
            appendJsonStr(a, &out, e.family) catch return;
            out.appendSlice(a, ",\"prebuilt_repo\":") catch return;
            appendJsonOptStr(a, &out, e.prebuilt_repo) catch return;
            out.appendSlice(a, ",\"prebuilt_url\":") catch return;
            appendJsonOptStr(a, &out, e.prebuilt_url) catch return;
            out.appendSlice(a, ",\"bf16_repo\":") catch return;
            appendJsonOptStr(a, &out, e.bf16_repo) catch return;
            out.appendSlice(a, ",\"recipe_repo\":") catch return;
            appendJsonOptStr(a, &out, e.recipe_repo) catch return;
            out.appendSlice(a, ",\"serve_cmd\":") catch return;
            appendJsonStr(a, &out, e.serve_cmd) catch return;
            out.appendSlice(a, ",\"needs_kernels\":") catch return;
            appendJsonStr(a, &out, e.needs_kernels.label()) catch return;
            var b: [128]u8 = undefined;
            const tail = std.fmt.bufPrint(&b, ",\"default_port\":{d},\"supports_npu\":{},\"supports_cpu\":{}", .{
                e.default_port, e.supports_npu, e.supports_cpu,
            }) catch return;
            out.appendSlice(a, tail) catch return;
            out.appendSlice(a, ",\"notes\":") catch return;
            appendJsonStr(a, &out, e.notes) catch return;
            out.append(a, '}') catch return;
        }
        out.append(a, ']') catch return;
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handleGetModels(self: *WebUiServer, cli: ws.SOCKET, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        const models = model_hub.scanLocalModels(a, self.io, self.models_dir) catch |err| {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", @errorName(err), allowed_origin);
            return;
        };
        defer model_hub.freeLocalModels(a, models);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        out.append(a, '[') catch return;
        for (models, 0..) |m, idx| {
            if (idx > 0) out.append(a, ',') catch return;
            out.appendSlice(a, "{\"name\":") catch return;
            appendJsonStr(a, &out, m.name) catch return;
            out.appendSlice(a, ",\"path\":") catch return;
            appendJsonStr(a, &out, m.path) catch return;
            out.appendSlice(a, ",\"kind\":") catch return;
            appendJsonStr(a, &out, m.kind.label()) catch return;

            var nb: [128]u8 = undefined;
            const s1 = std.fmt.bufPrint(&nb, ",\"size_bytes\":{d},\"valid\":{},\"safetensors_shards\":{d}", .{
                m.size_bytes, m.valid, m.safetensors_shards,
            }) catch return;
            out.appendSlice(a, s1) catch return;

            if (m.xdna_version) |v| {
                out.appendSlice(a, std.fmt.bufPrint(&nb, ",\"xdna_version\":{d}", .{v}) catch return) catch return;
            } else out.appendSlice(a, ",\"xdna_version\":null") catch return;

            if (m.xdna_n_tensors) |nt| {
                out.appendSlice(a, std.fmt.bufPrint(&nb, ",\"xdna_n_tensors\":{d}", .{nt}) catch return) catch return;
            } else out.appendSlice(a, ",\"xdna_n_tensors\":null") catch return;

            if (m.xdna_flags) |fl| {
                out.appendSlice(a, std.fmt.bufPrint(&nb, ",\"xdna_flags\":{d}", .{fl}) catch return) catch return;
            } else out.appendSlice(a, ",\"xdna_flags\":null") catch return;

            out.appendSlice(a, ",\"xdna_arch\":") catch return;
            appendJsonOptStr(a, &out, m.xdna_arch) catch return;
            out.appendSlice(a, ",\"safetensors_model_type\":") catch return;
            appendJsonOptStr(a, &out, m.safetensors_model_type) catch return;
            out.append(a, '}') catch return;
        }
        out.append(a, ']') catch return;
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handleGetJobs(self: *WebUiServer, cli: ws.SOCKET, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        const json = self.jobs.formatJobsJson(a) catch |err| {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", @errorName(err), allowed_origin);
            return;
        };
        defer a.free(json);
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", json, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handlePostDownload(self: *WebUiServer, cli: ws.SOCKET, body: []const u8, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{ .ignore_unknown_fields = true }) catch {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Malformed JSON body", allowed_origin);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Expected JSON object", allowed_origin);
            return;
        }
        const obj = parsed.value.object;
        const src_str = getJsonStr(obj, "source") orelse {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Missing 'source' field", allowed_origin);
            return;
        };
        const source: DownloadSource = if (std.mem.eql(u8, src_str, "catalog"))
            .catalog
        else if (std.mem.eql(u8, src_str, "hf"))
            .hf
        else if (std.mem.eql(u8, src_str, "url"))
            .url
        else {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Invalid 'source' (expected catalog, hf, or url)", allowed_origin);
            return;
        };

        const id_or_repo = getJsonStr(obj, "id_or_repo") orelse "";
        const url = getJsonStr(obj, "url") orelse "";
        const filename = getJsonStr(obj, "filename");
        const rev = getJsonStr(obj, "rev") orelse "main";
        const prefer_prebuilt = getJsonBool(obj, "prefer_prebuilt", true);

        const job_id = self.jobs.startDownload(.{
            .source = source,
            .id_or_repo = id_or_repo,
            .url = url,
            .filename = filename,
            .rev = rev,
            .prefer_prebuilt = prefer_prebuilt,
            .models_dir = self.models_dir,
        }) catch |err| {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", @errorName(err), allowed_origin);
            return;
        };

        var rbuf: [64]u8 = undefined;
        const resp = std.fmt.bufPrint(&rbuf, "{{\"job_id\":{d}}}", .{job_id}) catch "{\"job_id\":0}";
        sendRawResponse(cli, "202 Accepted", "application/json; charset=utf-8", resp, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handlePostInspect(self: *WebUiServer, cli: ws.SOCKET, body: []const u8, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{ .ignore_unknown_fields = true }) catch {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Malformed JSON body", allowed_origin);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Expected JSON object", allowed_origin);
            return;
        }
        const path = getJsonStr(parsed.value.object, "path") orelse {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Missing 'path' field", allowed_origin);
            return;
        };
        if (path.len == 0) {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Empty 'path' field", allowed_origin);
            return;
        }
        for (path) |c| {
            if (c == 0 or c < 0x20 or c == 0x7F) {
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "InvalidPathCharacter", allowed_origin);
                return;
            }
        }
        var seg_it = std.mem.splitAny(u8, path, "/\\");
        while (seg_it.next()) |seg| {
            if (std.mem.eql(u8, seg, "..")) {
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "PathTraversal", allowed_origin);
                return;
            }
        }

        // Enforce strict `models_dir` confinement BEFORE checking file existence or opening on disk.
        const resolved_path: []u8 = if (std.fs.path.isAbsolute(path)) blk: {
            const within = model_hub.isPathWithinDir(a, self.io, self.models_dir, path) catch {
                sendJsonError(a, cli, "403 Forbidden", "forbidden", "PathOutsideModelsDir", allowed_origin);
                return;
            };
            if (!within) {
                sendJsonError(a, cli, "403 Forbidden", "forbidden", "PathOutsideModelsDir", allowed_origin);
                return;
            }
            break :blk a.dupe(u8, path) catch {
                sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Out of memory", allowed_origin);
                return;
            };
        } else blk: {
            break :blk model_hub.resolveSafeDestPath(a, self.models_dir, path) catch |err| {
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", @errorName(err), allowed_origin);
                return;
            };
        };
        defer a.free(resolved_path);

        // If the target exists on disk, also verify its canonical path cannot escape `models_dir` via symlinks.
        if (std.Io.Dir.cwd().realPathFileAlloc(self.io, resolved_path, a)) |real_path| {
            defer a.free(real_path);
            const real_within = model_hub.isPathWithinDir(a, self.io, self.models_dir, real_path) catch false;
            if (!real_within) {
                sendJsonError(a, cli, "403 Forbidden", "forbidden", "PathOutsideModelsDir", allowed_origin);
                return;
            }
        } else |_| {}

        var sum = model_hub.inspectXdnaSummary(a, self.io, resolved_path) catch |err| switch (err) {
            error.FileNotFound => {
                sendJsonError(a, cli, "404 Not Found", "not_found", "Model file not found", allowed_origin);
                return;
            },
            else => {
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", @errorName(err), allowed_origin);
                return;
            },
        };
        defer sum.deinit(a);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        out.appendSlice(a, "{\"path\":") catch return;
        appendJsonStr(a, &out, sum.path) catch return;
        var nb: [256]u8 = undefined;
        const head = std.fmt.bufPrint(
            &nb,
            ",\"file_size\":{d},\"version\":{d},\"flags\":{d},\"n_tensors\":{d},\"n_kv\":{d},\"checksum_ok\":{},\"all_aligned_4k\":{},\"avg_cos\":{d:.6},\"min_cos\":{d:.6},\"max_rmse\":{d:.6}",
            .{
                sum.file_size,
                sum.version,
                sum.flags,
                sum.n_tensors,
                sum.n_kv,
                sum.checksum_ok,
                sum.all_aligned_4k,
                sum.avg_cos,
                sum.min_cos,
                sum.max_rmse,
            },
        ) catch return;
        out.appendSlice(a, head) catch return;
        out.appendSlice(a, ",\"arch\":") catch return;
        appendJsonOptStr(a, &out, sum.arch) catch return;
        out.appendSlice(a, ",\"tensors\":[") catch return;
        for (sum.tensors, 0..) |t, ti| {
            if (ti > 0) out.append(a, ',') catch return;
            out.appendSlice(a, "{\"name\":") catch return;
            appendJsonStr(a, &out, t.name) catch return;
            out.appendSlice(a, ",\"dtype\":") catch return;
            appendJsonStr(a, &out, t.dtype) catch return;
            var tb: [256]u8 = undefined;
            const ts = std.fmt.bufPrint(
                &tb,
                ",\"ndims\":{d},\"dims\":[{d},{d},{d},{d}],\"data_offset\":{d},\"byte_len\":{d},\"aligned_4k\":{},\"rmse\":{d:.6},\"cos\":{d:.6}}}",
                .{
                    t.ndims,
                    t.dims[0],
                    t.dims[1],
                    t.dims[2],
                    t.dims[3],
                    t.data_offset,
                    t.byte_len,
                    t.aligned_4k,
                    t.rmse,
                    t.cos,
                },
            ) catch return;
            out.appendSlice(a, ts) catch return;
        }
        out.appendSlice(a, "]}") catch return;
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handlePostServerStart(self: *WebUiServer, cli: ws.SOCKET, body: []const u8, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{ .ignore_unknown_fields = true }) catch {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Malformed JSON body", allowed_origin);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Expected JSON object", allowed_origin);
            return;
        }
        const obj = parsed.value.object;
        const serve_cmd = getJsonStr(obj, "serve_cmd") orelse {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Missing 'serve_cmd' field", allowed_origin);
            return;
        };
        const model_path = getJsonStr(obj, "model_path") orelse {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Missing 'model_path' field", allowed_origin);
            return;
        };
        const port_u16: u16 = blk: {
            if (obj.get("port")) |pv| {
                if (pv == .integer and pv.integer >= 0 and pv.integer <= 65535) {
                    break :blk @intCast(pv.integer);
                }
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Invalid 'port'", allowed_origin);
                return;
            }
            break :blk 0;
        };

        var c3_npu_dir: ?[]const u8 = getJsonStr(obj, "cascade3_npu_dir");
        var df_path: ?[]const u8 = getJsonStr(obj, "dflash_path");
        var kb16_arg: ?[]const u8 = getJsonStr(obj, "kernels_b16_dir") orelse self.kernels_b16_dir;
        var hymt_fast: ?bool = if (obj.get("hymt_fast_decode")) |hv| (if (hv == .bool) hv.bool else null) else null;
        var threads_arg: ?u32 = if (obj.get("threads")) |tv| (if (tv == .integer and tv.integer >= 1 and tv.integer <= 64) @intCast(tv.integer) else null) else null;
        var no_npu: bool = getJsonBool(obj, "no_npu", false);
        if (obj.get("env")) |ev| {
            if (ev == .object) {
                if (getJsonStr(ev.object, "TRIHELIX_CASCADE3_NPU_DIR")) |d| c3_npu_dir = d;
                if (getJsonStr(ev.object, "TRIHELIX_UNIV_B16_DIR")) |d| kb16_arg = d;
                if (getJsonStr(ev.object, "TRIHELIX_DFLASH")) |d| df_path = d;
                if (getJsonStr(ev.object, "TRIHELIX_CASCADE3_DFLASH")) |d| df_path = d;
                if (getJsonStr(ev.object, "TRIHELIX_HYMT_FAST_DECODE")) |hf| {
                    hymt_fast = std.mem.eql(u8, hf, "1") or std.ascii.eqlIgnoreCase(hf, "true");
                }
                if (getJsonStr(ev.object, "TRIHELIX_THREADS")) |ts| {
                    if (std.fmt.parseInt(u32, ts, 10)) |t| {
                        if (t >= 1 and t <= 64) threads_arg = t;
                    } else |_| {}
                }
                if (getJsonStr(ev.object, "TRIHELIX_NO_NPU")) |nn| {
                    if (std.mem.eql(u8, nn, "1") or std.ascii.eqlIgnoreCase(nn, "true")) no_npu = true;
                }
            }
        }
        if (no_npu) kb16_arg = null;

        const kdir_arg = getJsonStr(obj, "kernels_dir") orelse self.kernels_dir;
        const host_arg = getJsonStr(obj, "host") orelse "127.0.0.1";
        if (getJsonBool(obj, "replace", false)) {
            self.server_mgr.stopServer();
        }
        var chosen_port = port_u16;
        if (getJsonBool(obj, "auto_port", false)) {
            if (chosen_port == 0) chosen_port = 9999;
            if (!process_mgr.isPortAvailable(self.io, host_arg, chosen_port)) {
                var cand: u16 = 9999;
                while (cand >= 9975) : (cand -= 1) {
                    if (process_mgr.isPortAvailable(self.io, host_arg, cand)) {
                        chosen_port = cand;
                        break;
                    }
                }
            }
        }

        self.server_mgr.startServer(.{
            .serve_cmd = serve_cmd,
            .model_path = model_path,
            .aux_path = getJsonStr(obj, "aux_path"),
            .head_path = getJsonStr(obj, "head_path"),
            .dit_path = getJsonStr(obj, "dit_path"),
            .vae_path = getJsonStr(obj, "vae_path"),
            .dflash_path = df_path,
            .kernels_dir = kdir_arg,
            .kernels_b16_dir = kb16_arg,
            .host = host_arg,
            .port = chosen_port,
            .cascade3_npu_dir = c3_npu_dir,
            .hymt_fast_decode = hymt_fast,
            .threads = threads_arg,
            .no_npu = no_npu,
        }) catch |err| {
            const status = switch (err) {
                error.ServerAlreadyRunning, error.PortInUse => "409 Conflict",
                else => "400 Bad Request",
            };
            sendJsonError(a, cli, status, "server_start_error", @errorName(err), allowed_origin);
            return;
        };

        var st = self.server_mgr.getStatus(a) catch {
            sendRawResponse(cli, "202 Accepted", "application/json; charset=utf-8", "{\"state\":\"starting\"}", allowed_origin, "Cache-Control: no-store\r\n");
            return;
        };
        defer st.deinit(a);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        out.appendSlice(a, "{\"state\":") catch return;
        appendJsonStr(a, &out, st.state.label()) catch return;
        out.appendSlice(a, ",\"serve_cmd\":") catch return;
        appendJsonOptStr(a, &out, st.serve_cmd) catch return;
        out.appendSlice(a, ",\"model_path\":") catch return;
        appendJsonOptStr(a, &out, st.model_path) catch return;
        out.appendSlice(a, ",\"host\":") catch return;
        appendJsonOptStr(a, &out, st.host) catch return;
        var nb: [64]u8 = undefined;
        out.appendSlice(a, std.fmt.bufPrint(&nb, ",\"port\":{d}", .{st.port}) catch return) catch return;
        if (st.pid) |pid| {
            out.appendSlice(a, std.fmt.bufPrint(&nb, ",\"pid\":{d}", .{pid}) catch return) catch return;
        } else {
            out.appendSlice(a, ",\"pid\":null") catch return;
        }
        out.append(a, '}') catch return;
        sendRawResponse(cli, "202 Accepted", "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handlePostServerStop(self: *WebUiServer, cli: ws.SOCKET, allowed_origin: ?[]const u8) void {
        self.server_mgr.stopServer();
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", "{\"state\":\"stopped\"}", allowed_origin, "Cache-Control: no-store\r\n");
    }

    /// Opt-in local weather lookup (only invoked when the user explicitly clicks "Live" weather).
    /// Rounds coordinates to ~100m precision and fetches WMO weather_code + temperature_2m from Open-Meteo.
    fn handlePostWeather(self: *WebUiServer, cli: ws.SOCKET, body: []const u8, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        var parsed = std.json.parseFromSlice(std.json.Value, a, body, .{ .ignore_unknown_fields = true }) catch {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Malformed JSON body", allowed_origin);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Expected JSON object", allowed_origin);
            return;
        }
        const lat_v = parsed.value.object.get("lat") orelse {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Missing lat", allowed_origin);
            return;
        };
        const lon_v = parsed.value.object.get("lon") orelse {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Missing lon", allowed_origin);
            return;
        };
        const lat: f64 = switch (lat_v) {
            .float => |f| f,
            .integer => |n| @floatFromInt(n),
            else => {
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Invalid lat", allowed_origin);
                return;
            },
        };
        const lon: f64 = switch (lon_v) {
            .float => |f| f,
            .integer => |n| @floatFromInt(n),
            else => {
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Invalid lon", allowed_origin);
                return;
            },
        };
        if (!std.math.isFinite(lat) or !std.math.isFinite(lon) or lat < -90.0 or lat > 90.0 or lon < -180.0 or lon > 180.0) {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Coordinates out of range", allowed_origin);
            return;
        }

        var url_buf: [256]u8 = undefined;
        const url = std.fmt.bufPrint(
            &url_buf,
            "https://api.open-meteo.com/v1/forecast?latitude={d:.3}&longitude={d:.3}&current=weather_code,temperature_2m,is_day",
            .{ lat, lon },
        ) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "URL format error", allowed_origin);
            return;
        };

        var client: std.http.Client = .{ .allocator = a, .io = self.io };
        defer client.deinit();
        const uri = std.Uri.parse(url) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Invalid weather URI", allowed_origin);
            return;
        };
        var req = client.request(.GET, uri, .{ .keep_alive = false }) catch {
            sendJsonError(a, cli, "502 Bad Gateway", "weather_unavailable", "Could not reach Open-Meteo (offline?)", allowed_origin);
            return;
        };
        defer req.deinit();
        req.sendBodiless() catch {
            sendJsonError(a, cli, "502 Bad Gateway", "weather_unavailable", "Weather request failed", allowed_origin);
            return;
        };
        var resp = req.receiveHead(&.{}) catch {
            sendJsonError(a, cli, "502 Bad Gateway", "weather_unavailable", "Weather response failed", allowed_origin);
            return;
        };
        if (resp.head.status != .ok) {
            sendJsonError(a, cli, "502 Bad Gateway", "weather_unavailable", "Upstream weather provider error", allowed_origin);
            return;
        }
        var tbuf: [4096]u8 = undefined;
        const br = resp.reader(&tbuf);
        const raw = br.allocRemaining(a, .limited(64 * 1024)) catch {
            sendJsonError(a, cli, "502 Bad Gateway", "weather_unavailable", "Failed reading weather payload", allowed_origin);
            return;
        };
        defer a.free(raw);

        var wp = std.json.parseFromSlice(std.json.Value, a, raw, .{ .ignore_unknown_fields = true }) catch {
            sendJsonError(a, cli, "502 Bad Gateway", "weather_unavailable", "Malformed weather JSON", allowed_origin);
            return;
        };
        defer wp.deinit();
        const cur_val = if (wp.value == .object) wp.value.object.get("current") else null;
        if (cur_val == null or cur_val.? != .object) {
            sendJsonError(a, cli, "502 Bad Gateway", "weather_unavailable", "Missing current weather object", allowed_origin);
            return;
        }
        const cur = cur_val.?.object;
        const code: i64 = if (cur.get("weather_code")) |v| switch (v) {
            .integer => |n| n,
            .float => |f| @intFromFloat(f),
            else => 0,
        } else 0;
        const temp_c: f64 = if (cur.get("temperature_2m")) |v| switch (v) {
            .float => |f| f,
            .integer => |n| @floatFromInt(n),
            else => 0.0,
        } else 0.0;
        const is_day: bool = if (cur.get("is_day")) |v| switch (v) {
            .integer => |n| n != 0,
            .bool => |b| b,
            else => true,
        } else true;

        const mode = mapWmoWeatherCode(code);
        var out_buf: [256]u8 = undefined;
        const out_json = std.fmt.bufPrint(
            &out_buf,
            "{{\"weather\":\"{s}\",\"temp_c\":{d:.1},\"code\":{d},\"is_day\":{}}}",
            .{ mode, temp_c, code, is_day },
        ) catch "{\"weather\":\"prism\",\"temp_c\":0.0,\"code\":0,\"is_day\":true}";
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", out_json, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handleGetServerLogs(self: *WebUiServer, cli: ws.SOCKET, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        var st = self.server_mgr.getStatus(a) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Failed to read server status", allowed_origin);
            return;
        };
        defer st.deinit(a);

        const logs = self.server_mgr.getLogs(a, 200) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Failed to read server logs", allowed_origin);
            return;
        };
        defer process_mgr.LogRing.freeSnapshot(a, logs);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        out.appendSlice(a, "{\"state\":") catch return;
        appendJsonStr(a, &out, st.state.label()) catch return;
        var b: [64]u8 = undefined;
        out.appendSlice(a, std.fmt.bufPrint(&b, ",\"health_ok\":{},\"health\":", .{st.health_ok}) catch return) catch return;
        if (st.health_body) |hb| {
            // Embed valid JSON object directly if parseable, else as string
            if (std.json.parseFromSlice(std.json.Value, a, hb, .{})) |pv| {
                pv.deinit();
                out.appendSlice(a, hb) catch return;
            } else |_| {
                appendJsonStr(a, &out, hb) catch return;
            }
        } else {
            out.appendSlice(a, "null") catch return;
        }
        out.appendSlice(a, ",\"logs\":[") catch return;
        for (logs, 0..) |line, idx| {
            if (idx > 0) out.append(a, ',') catch return;
            appendJsonStr(a, &out, line) catch return;
        }
        out.appendSlice(a, "]}") catch return;
        sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handlePostChat(self: *WebUiServer, cli: ws.SOCKET, body: []const u8, allowed_origin: ?[]const u8) void {
        const a = self.allocator;
        var st = self.server_mgr.getStatus(a) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Failed to query managed server", allowed_origin);
            return;
        };
        defer st.deinit(a);

        if (st.state == .stopped or st.state == .crashed or st.port == 0) {
            sendJsonError(a, cli, "409 Conflict", "server_not_running", "No managed inference server is currently running", allowed_origin);
            return;
        }

        const cmd = st.serve_cmd orelse "serve-cascade3";
        const host = process_mgr.probeHostForConnect(st.host orelse "127.0.0.1");

        if (std.mem.eql(u8, cmd, "serve-music")) {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            const url = std.fmt.allocPrint(a, "http://{s}:{d}/", .{ host, st.port }) catch return;
            defer a.free(url);
            out.appendSlice(a, "{\"mode\":\"music\",\"serve_cmd\":\"serve-music\",\"studio_url\":") catch return;
            appendJsonStr(a, &out, url) catch return;
            out.appendSlice(a, ",\"state\":") catch return;
            appendJsonStr(a, &out, st.state.label()) catch return;
            out.append(a, '}') catch return;
            sendRawResponse(cli, "200 OK", "application/json; charset=utf-8", out.items, allowed_origin, "Cache-Control: no-store\r\n");
            return;
        }

        // Validate body is valid JSON before proxying
        if (body.len == 0) {
            sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Empty request body", allowed_origin);
            return;
        }
        {
            var chk = std.json.parseFromSlice(std.json.Value, a, body, .{ .ignore_unknown_fields = true }) catch {
                sendJsonError(a, cli, "400 Bad Request", "invalid_request_error", "Malformed JSON body", allowed_origin);
                return;
            };
            chk.deinit();
        }

        const upstream_path = if (std.mem.eql(u8, cmd, "serve-embed"))
            "/v1/embeddings"
        else if (std.mem.eql(u8, cmd, "serve-decision"))
            "/v1/systemone"
        else
            "/v1/chat/completions";

        const upstream_url = std.fmt.allocPrint(a, "http://{s}:{d}{s}", .{ host, st.port, upstream_path }) catch return;
        defer a.free(upstream_url);
        const uri = std.Uri.parse(upstream_url) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "proxy_error", "Invalid upstream URL", allowed_origin);
            return;
        };

        var client: std.http.Client = .{ .allocator = a, .io = self.io };
        defer client.deinit();

        var req = client.request(.POST, uri, .{
            .redirect_behavior = .not_allowed,
            .keep_alive = false,
            .headers = .{
                .content_type = .{ .override = "application/json" },
            },
        }) catch |err| {
            sendJsonError(a, cli, "502 Bad Gateway", "proxy_error", @errorName(err), allowed_origin);
            return;
        };
        defer req.deinit();

        const mutable_body = a.dupe(u8, body) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Out of memory", allowed_origin);
            return;
        };
        defer a.free(mutable_body);

        req.sendBodyComplete(mutable_body) catch |err| {
            sendJsonError(a, cli, "502 Bad Gateway", "proxy_error", @errorName(err), allowed_origin);
            return;
        };

        var resp = req.receiveHead(&.{}) catch |err| {
            sendJsonError(a, cli, "502 Bad Gateway", "proxy_error", @errorName(err), allowed_origin);
            return;
        };

        const ctype = resp.head.content_type orelse "application/json; charset=utf-8";
        const is_sse = containsIgnoreCase(ctype, "text/event-stream");

        var status_buf: [64]u8 = undefined;
        const status_line = std.fmt.bufPrint(&status_buf, "{d} {s}", .{
            @intFromEnum(resp.head.status),
            resp.head.reason,
        }) catch "200 OK";

        var transfer_buf: [8192]u8 = undefined;
        const body_reader = resp.reader(&transfer_buf);

        if (is_sse) {
            var hdr_buf: [512]u8 = undefined;
            var hw: std.Io.Writer = .fixed(&hdr_buf);
            hw.print("HTTP/1.1 {s}\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n", .{status_line}) catch return;
            if (allowed_origin) |org| {
                hw.print("Access-Control-Allow-Origin: {s}\r\nVary: Origin\r\n", .{org}) catch return;
            }
            hw.writeAll("\r\n") catch return;
            if (!sendAll(cli, hw.buffered())) return;

            while (true) {
                const chunk = body_reader.peekGreedy(1) catch |err| switch (err) {
                    error.EndOfStream => break,
                    error.ReadFailed => break,
                };
                if (chunk.len == 0) break;
                if (!sendAll(cli, chunk)) break;
                body_reader.toss(chunk.len);
            }
            return;
        }

        const resp_bytes = body_reader.allocRemaining(a, .limited(MAX_HTTP_BODY_BYTES)) catch |err| {
            sendJsonError(a, cli, "502 Bad Gateway", "proxy_error", @errorName(err), allowed_origin);
            return;
        };
        defer a.free(resp_bytes);

        sendRawResponse(cli, status_line, ctype, resp_bytes, allowed_origin, "Cache-Control: no-store\r\n");
    }

    fn handleMusicProxy(
        self: *WebUiServer,
        cli: ws.SOCKET,
        method: std.http.Method,
        upstream_path: []const u8,
        body: []const u8,
        allowed_origin: ?[]const u8,
    ) void {
        const a = self.allocator;
        var st = self.server_mgr.getStatus(a) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Failed to query managed server", allowed_origin);
            return;
        };
        defer st.deinit(a);

        if (st.state == .stopped or st.state == .crashed or st.port == 0 or st.serve_cmd == null or !std.mem.eql(u8, st.serve_cmd.?, "serve-music")) {
            sendJsonError(a, cli, "409 Conflict", "music_not_running", "ACE Music Studio is not running. Launch the ACE Music Studio preset first.", allowed_origin);
            return;
        }

        const host = process_mgr.probeHostForConnect(st.host orelse "127.0.0.1");
        const upstream_url = std.fmt.allocPrint(a, "http://{s}:{d}{s}", .{ host, st.port, upstream_path }) catch return;
        defer a.free(upstream_url);
        const uri = std.Uri.parse(upstream_url) catch {
            sendJsonError(a, cli, "500 Internal Server Error", "proxy_error", "Invalid music upstream URL", allowed_origin);
            return;
        };

        var client: std.http.Client = .{ .allocator = a, .io = self.io };
        defer client.deinit();

        var req = client.request(method, uri, .{
            .redirect_behavior = .not_allowed,
            .keep_alive = false,
            .headers = .{
                .content_type = if (method == .POST) .{ .override = "application/json" } else .default,
            },
        }) catch |err| {
            sendJsonError(a, cli, "502 Bad Gateway", "music_proxy_error", @errorName(err), allowed_origin);
            return;
        };
        defer req.deinit();

        if (method == .POST) {
            const mut_b = a.dupe(u8, body) catch {
                sendJsonError(a, cli, "500 Internal Server Error", "server_error", "Out of memory", allowed_origin);
                return;
            };
            defer a.free(mut_b);
            req.sendBodyComplete(mut_b) catch |err| {
                sendJsonError(a, cli, "502 Bad Gateway", "music_proxy_error", @errorName(err), allowed_origin);
                return;
            };
        } else {
            req.sendBodiless() catch |err| {
                sendJsonError(a, cli, "502 Bad Gateway", "music_proxy_error", @errorName(err), allowed_origin);
                return;
            };
        }

        var resp = req.receiveHead(&.{}) catch |err| {
            sendJsonError(a, cli, "502 Bad Gateway", "music_proxy_error", @errorName(err), allowed_origin);
            return;
        };
        const ctype = resp.head.content_type orelse "application/json; charset=utf-8";
        var status_buf: [64]u8 = undefined;
        const status_line = std.fmt.bufPrint(&status_buf, "{d} {s}", .{
            @intFromEnum(resp.head.status),
            resp.head.reason,
        }) catch "200 OK";

        var tbuf: [8192]u8 = undefined;
        const br = resp.reader(&tbuf);
        const max_bytes: usize = 64 * 1024 * 1024;
        const resp_bytes = br.allocRemaining(a, .limited(max_bytes)) catch |err| {
            sendJsonError(a, cli, "502 Bad Gateway", "music_proxy_error", @errorName(err), allowed_origin);
            return;
        };
        defer a.free(resp_bytes);

        sendRawResponse(cli, status_line, ctype, resp_bytes, allowed_origin, "Cache-Control: no-store\r\n");
    }
};

fn getJsonStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) bool {
    const v = obj.get(key) orelse return default_val;
    return if (v == .bool) v.bool else default_val;
}

// =============================================================================
// Signal Handling, Browser Auto-Launch, and CLI Entrypoint `run()`
// =============================================================================

var g_shutdown_requested: std.atomic.Value(bool) = .init(false);

const sig_native = if (hrx.is_windows) struct {
    pub extern "kernel32" fn SetConsoleCtrlHandler(HandlerRoutine: ?*const fn (u32) callconv(.winapi) hrx.win.BOOL, Add: hrx.win.BOOL) callconv(.winapi) hrx.win.BOOL;
    fn onCtrl(_: u32) callconv(.winapi) hrx.win.BOOL {
        g_shutdown_requested.store(true, .release);
        return 1;
    }
    pub fn register() void {
        _ = SetConsoleCtrlHandler(onCtrl, 1);
    }
} else if (hrx.is_linux) struct {
    extern "c" fn signal(sig: c_int, handler: *const fn (c_int) callconv(.c) void) usize;
    fn onSignal(_: c_int) callconv(.c) void {
        g_shutdown_requested.store(true, .release);
    }
    pub fn register() void {
        _ = signal(2, onSignal); // SIGINT
        _ = signal(15, onSignal); // SIGTERM
    }
} else struct {
    pub fn register() void {}
};

fn hasLinuxDisplay() bool {
    if (comptime !hrx.is_linux) return false;
    var buf: [512]u8 = undefined;
    if (hrx.getEnv("DISPLAY", &buf)) |d| {
        if (d.len > 0) return true;
    }
    if (hrx.getEnv("WAYLAND_DISPLAY", &buf)) |w| {
        if (w.len > 0) return true;
    }
    return false;
}

fn launchBrowserNonFatal(allocator: std.mem.Allocator, io: std.Io, url: []const u8) void {
    const argv: []const []const u8 = if (comptime hrx.is_windows)
        &.{ "cmd", "/c", "start", "", url }
    else if (comptime hrx.is_linux) blk: {
        if (!hasLinuxDisplay()) return;
        break :blk &.{ "xdg-open", url };
    } else return;

    const url_dup = allocator.dupe(u8, url) catch return;
    const Launcher = struct {
        a: std.mem.Allocator,
        io: std.Io,
        u: []u8,
        fn go(ctx: @This()) void {
            defer ctx.a.free(ctx.u);
            const cmd_argv: []const []const u8 = if (comptime hrx.is_windows)
                &.{ "cmd", "/c", "start", "", ctx.u }
            else
                &.{ "xdg-open", ctx.u };
            var child = std.process.spawn(ctx.io, .{
                .exe = .detect,
                .argv = cmd_argv,
                .stdin = .ignore,
                .stdout = .ignore,
                .stderr = .ignore,
                .create_no_window = true,
            }) catch return;
            _ = child.wait(ctx.io) catch {};
        }
    };
    _ = argv;
    if (std.Thread.spawn(.{}, Launcher.go, .{Launcher{ .a = allocator, .io = io, .u = url_dup }})) |thr| {
        thr.detach();
    } else |_| {
        allocator.free(url_dup);
    }
}

fn writeConsole(s: []const u8) void {
    if (comptime !hrx.is_supported) return;
    if (hrx.win.GetStdHandle(hrx.win.STD_OUTPUT_HANDLE)) |h| {
        var w: hrx.win.DWORD = 0;
        _ = hrx.win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
    }
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var port_val: u16 = DEFAULT_WEB_PORT;
    var port_explicit = false;
    var host_val: []const u8 = "127.0.0.1";
    var host_explicit = false;
    var no_open = false;

    var env_buf: [64]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_WEB_PORT", &env_buf)) |pstr| {
        if (std.fmt.parseInt(u16, pstr, 10)) |p| {
            if (p > 0) port_val = p;
        } else |_| {}
    }

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--no-open")) {
            no_open = true;
        } else if (std.mem.eql(u8, arg, "--port") and i + 1 < args.len) {
            i += 1;
            port_val = try std.fmt.parseInt(u16, args[i], 10);
            port_explicit = true;
        } else if (std.mem.eql(u8, arg, "--host") and i + 1 < args.len) {
            i += 1;
            host_val = args[i];
            host_explicit = true;
        } else if (!std.mem.startsWith(u8, arg, "-")) {
            if (!port_explicit) {
                if (std.fmt.parseInt(u16, arg, 10)) |p| {
                    port_val = p;
                    port_explicit = true;
                    continue;
                } else |_| {}
            }
            if (!host_explicit) {
                host_val = arg;
                host_explicit = true;
            }
        }
    }

    g_shutdown_requested.store(false, .release);
    sig_native.register();

    const srv = WebUiServer.start(allocator, io, .{
        .host = host_val,
        .port = port_val,
    }) catch |err| blk: {
        if (err == error.BindFailed and !port_explicit) {
            break :blk try WebUiServer.start(allocator, io, .{
                .host = host_val,
                .port = 0,
            });
        }
        return err;
    };
    defer srv.stop();

    const disp_host = process_mgr.probeHostForConnect(host_val);
    const url = try std.fmt.allocPrint(allocator, "http://{s}:{d}/", .{ disp_host, srv.port() });
    defer allocator.free(url);

    var banner_buf: [512]u8 = undefined;
    const banner = std.fmt.bufPrint(
        &banner_buf,
        "\n====================================================================\n" ++
            "  TriHelix WebUI v" ++ WEBUI_VERSION ++ " READY\n" ++
            "  URL        : {s}\n" ++
            "  Models Dir : {s}\n" ++
            "  Ctrl+C to stop (cleanly shuts down managed servers)\n" ++
            "====================================================================\n",
        .{ url, srv.models_dir },
    ) catch "";
    writeConsole(banner);

    if (!no_open and isLoopbackBindHost(host_val)) {
        launchBrowserNonFatal(allocator, io, url);
    }

    while (!g_shutdown_requested.load(.acquire)) {
        io.sleep(.fromMilliseconds(100), .awake) catch {};
    }
    writeConsole("\n[trihelix web] shutting down...\n");
}

// =============================================================================
// Loopback Integration Tests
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

fn httpTestCall(
    allocator: std.mem.Allocator,
    io: std.Io,
    method: std.http.Method,
    url: []const u8,
    body_opt: ?[]const u8,
    extra_headers: []const std.http.Header,
) !struct { status: std.http.Status, content_type: ?[]u8, body: []u8 } {
    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    const uri = try std.Uri.parse(url);
    var req = try client.request(method, uri, .{
        .redirect_behavior = .not_allowed,
        .keep_alive = false,
        .extra_headers = extra_headers,
        .headers = .{
            .content_type = if (body_opt != null) .{ .override = "application/json" } else .default,
        },
    });
    defer req.deinit();

    if (body_opt) |b| {
        const mut_b = try allocator.dupe(u8, b);
        defer allocator.free(mut_b);
        try req.sendBodyComplete(mut_b);
    } else {
        try req.sendBodiless();
    }

    var resp = try req.receiveHead(&.{});
    const ct_dup: ?[]u8 = if (resp.head.content_type) |ct| try allocator.dupe(u8, ct) else null;
    errdefer if (ct_dup) |c| allocator.free(c);

    var tbuf: [4096]u8 = undefined;
    const br = resp.reader(&tbuf);
    const bytes = try br.allocRemaining(allocator, .limited(4 * 1024 * 1024));
    return .{ .status = resp.head.status, .content_type = ct_dup, .body = bytes };
}

pub fn mapWmoWeatherCode(code: i64) []const u8 {
    if (code <= 1) return "sunny";
    if (code <= 48) return "cloudy";
    if ((code >= 71 and code <= 77) or code == 85 or code == 86) return "snow";
    return "rain";
}

test "mapWmoWeatherCode maps clear, cloudy, snow, and rain cleanly" {
    try std.testing.expectEqualStrings("sunny", mapWmoWeatherCode(0));
    try std.testing.expectEqualStrings("sunny", mapWmoWeatherCode(1));
    try std.testing.expectEqualStrings("cloudy", mapWmoWeatherCode(3));
    try std.testing.expectEqualStrings("cloudy", mapWmoWeatherCode(45));
    try std.testing.expectEqualStrings("rain", mapWmoWeatherCode(61));
    try std.testing.expectEqualStrings("snow", mapWmoWeatherCode(73));
    try std.testing.expectEqualStrings("snow", mapWmoWeatherCode(85));
    try std.testing.expectEqualStrings("rain", mapWmoWeatherCode(95));
}

test "isAllowedLoopbackOrigin enforces loopback-only control plane" {
    try std.testing.expect(isAllowedLoopbackOrigin("http://127.0.0.1:8090"));
    try std.testing.expect(isAllowedLoopbackOrigin("http://localhost:8090"));
    try std.testing.expect(isAllowedLoopbackOrigin("https://[::1]:8090"));
    try std.testing.expect(!isAllowedLoopbackOrigin("https://evil.example"));
    try std.testing.expect(!isAllowedLoopbackOrigin("http://127.0.0.1.evil.com"));
    try std.testing.expect(!isAllowedLoopbackOrigin("null"));
    try std.testing.expect(!isAllowedLoopbackOrigin(""));
}

test "WebUiServer full loopback integration (assets, REST API, jobs, inspect, server, SSE proxy, CSRF, errors)" {
    if (comptime !hrx.is_supported) return;

    const a = std.testing.allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // 1. Write a valid synthetic `.xdna` file in models_dir
    const xfmt = @import("xdna_format.zig");
    var wr = xfmt.XdnaWriter.init(a, xfmt.FLAG_MSE_CALIBRATED);
    defer wr.deinit();
    try wr.addKvStr("arch", "cascade3");
    const tdata: [64]u8 = @splat(0x55);
    try wr.addTensor("blk.0.attn", .iron_int4_mi8, &.{ 8, 8 }, &tdata, 0.01, 0.999);
    const xdna_blob = try wr.serializeToSlice();
    defer a.free(xdna_blob);
    try tmp.dir.writeFile(io, .{ .sub_path = "demo.xdna", .data = xdna_blob });

    // Start mock HTTP server for /api/download test
    const dl_listen: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var dl_srv = try dl_listen.listen(io, .{ .reuse_address = true });
    defer dl_srv.deinit(io);
    const dl_port = dl_srv.socket.address.getPort();

    const DlMock = struct {
        srv: *std.Io.net.Server,
        io: std.Io,
        payload: []const u8,
        stop: std.atomic.Value(bool) = .init(false),
        fn serve(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                var stream = self.srv.accept(self.io) catch break;
                defer stream.close(self.io);
                var rb: [4096]u8 = undefined;
                var wb: [4096]u8 = undefined;
                var sr = stream.reader(self.io, &rb);
                var sw = stream.writer(self.io, &wb);
                var hs = std.http.Server.init(&sr.interface, &sw.interface);
                var r = hs.receiveHead() catch continue;
                if (std.mem.eql(u8, r.head.target, "/stop")) {
                    _ = r.respond("ok", .{ .keep_alive = false }) catch {};
                    break;
                }
                _ = r.respond(self.payload, .{ .keep_alive = false }) catch {};
            }
        }
    };
    var dl_mock = DlMock{ .srv = &dl_srv, .io = io, .payload = xdna_blob };
    const dl_thr = try std.Thread.spawn(.{}, DlMock.serve, .{&dl_mock});
    defer {
        dl_mock.stop.store(true, .release);
        const stop_u = std.fmt.allocPrint(a, "http://127.0.0.1:{d}/stop", .{dl_port}) catch unreachable;
        defer a.free(stop_u);
        var wc: std.http.Client = .{ .allocator = a, .io = io };
        defer wc.deinit();
        _ = wc.fetch(.{ .location = .{ .url = stop_u }, .keep_alive = false }) catch {};
        dl_thr.join();
    }

    // Start WebUiServer on ephemeral port
    const web = try WebUiServer.start(a, io, .{
        .host = "127.0.0.1",
        .port = 0,
        .models_dir = tmp_abs,
    });
    defer web.stop();
    const wport = web.port();
    try std.testing.expect(wport > 0);

    // Helper for building WebUI URLs
    const u = struct {
        fn make(alloc: std.mem.Allocator, p: u16, path: []const u8) ![]u8 {
            return std.fmt.allocPrint(alloc, "http://127.0.0.1:{d}{s}", .{ p, path });
        }
    };

    // 2. Static assets + /health
    {
        const checks = [_]struct { path: []const u8, needle: []const u8 }{
            .{ .path = "/", .needle = "TriHelix Workbench" },
            .{ .path = "/app.css", .needle = "--bg-void: #0B1020" },
            .{ .path = "/app.js", .needle = "/api/chat" },
            .{ .path = "/assets/trihelix-logo.svg", .needle = "<svg" },
            .{ .path = "/health", .needle = "\"engine\":\"trihelix-webui\"" },
        };
        for (checks) |c| {
            const url = try u.make(a, wport, c.path);
            defer a.free(url);
            const r = try httpTestCall(a, io, .GET, url, null, &.{});
            defer {
                if (r.content_type) |ct| a.free(ct);
                a.free(r.body);
            }
            try std.testing.expectEqual(std.http.Status.ok, r.status);
            try std.testing.expect(std.mem.indexOf(u8, r.body, c.needle) != null);
        }
    }

    // 3. GET /api/system, /api/catalog, /api/models
    {
        const sys_u = try u.make(a, wport, "/api/system");
        defer a.free(sys_u);
        const r = try httpTestCall(a, io, .GET, sys_u, null, &.{});
        defer {
            if (r.content_type) |ct| a.free(ct);
            a.free(r.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"version\":\"1.0.0\"") != null);
    }
    {
        const cat_u = try u.make(a, wport, "/api/catalog");
        defer a.free(cat_u);
        const r = try httpTestCall(a, io, .GET, cat_u, null, &.{});
        defer {
            if (r.content_type) |ct| a.free(ct);
            a.free(r.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "qwen4-35b-a3b") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "ace-music-v1-flash") != null);
    }
    {
        const mod_u = try u.make(a, wport, "/api/models");
        defer a.free(mod_u);
        const r = try httpTestCall(a, io, .GET, mod_u, null, &.{});
        defer {
            if (r.content_type) |ct| a.free(ct);
            a.free(r.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "demo.xdna") != null);
    }

    // 4. POST /api/inspect (200 for valid inside models_dir, 404 inside models_dir, 400/403 confinement)
    {
        const ins_u = try u.make(a, wport, "/api/inspect");
        defer a.free(ins_u);
        const xdna_path = try std.fs.path.join(a, &.{ tmp_abs, "demo.xdna" });
        defer a.free(xdna_path);
        const payload = try std.json.Stringify.valueAlloc(a, .{ .path = xdna_path }, .{});
        defer a.free(payload);

        const r = try httpTestCall(a, io, .POST, ins_u, payload, &.{});
        defer {
            if (r.content_type) |ct| a.free(ct);
            a.free(r.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"checksum_ok\":true") != null);

        // Relative path inside models_dir also succeeds
        const rel_r = try httpTestCall(a, io, .POST, ins_u, "{\"path\":\"demo.xdna\"}", &.{});
        defer {
            if (rel_r.content_type) |ct| a.free(ct);
            a.free(rel_r.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, rel_r.status);
        try std.testing.expect(std.mem.indexOf(u8, rel_r.body, "\"checksum_ok\":true") != null);

        // Missing file inside models_dir returns 404
        const miss_in_r = try httpTestCall(a, io, .POST, ins_u, "{\"path\":\"missing.xdna\"}", &.{});
        defer {
            if (miss_in_r.content_type) |ct| a.free(ct);
            a.free(miss_in_r.body);
        }
        try std.testing.expectEqual(std.http.Status.not_found, miss_in_r.status);

        // Traversal `../escape.xdna` rejected with 400
        const trav_r = try httpTestCall(a, io, .POST, ins_u, "{\"path\":\"../escape.xdna\"}", &.{});
        defer {
            if (trav_r.content_type) |ct| a.free(ct);
            a.free(trav_r.body);
        }
        try std.testing.expectEqual(std.http.Status.bad_request, trav_r.status);
        try std.testing.expect(std.mem.indexOf(u8, trav_r.body, "PathTraversal") != null);

        // Host path `/etc/passwd` rejected BEFORE opening file (no BadXdnaMagic oracle)
        const etc_r = try httpTestCall(a, io, .POST, ins_u, "{\"path\":\"/etc/passwd\"}", &.{});
        defer {
            if (etc_r.content_type) |ct| a.free(ct);
            a.free(etc_r.body);
        }
        try std.testing.expectEqual(std.http.Status.forbidden, etc_r.status);
        try std.testing.expect(std.mem.indexOf(u8, etc_r.body, "PathOutsideModelsDir") != null);

        // Nonexistent outside path rejected with 403 PathOutsideModelsDir BEFORE checking disk (no 404 oracle)
        const miss_out_r = try httpTestCall(a, io, .POST, ins_u, "{\"path\":\"/nonexistent/missing.xdna\"}", &.{});
        defer {
            if (miss_out_r.content_type) |ct| a.free(ct);
            a.free(miss_out_r.body);
        }
        try std.testing.expectEqual(std.http.Status.forbidden, miss_out_r.status);
        try std.testing.expect(std.mem.indexOf(u8, miss_out_r.body, "PathOutsideModelsDir") != null);

        // Valid `.xdna` located outside models_dir rejected with 403 PathOutsideModelsDir
        var out_tmp = std.testing.tmpDir(.{});
        defer out_tmp.cleanup();
        try out_tmp.dir.writeFile(io, .{ .sub_path = "outside.xdna", .data = xdna_blob });
        const out_abs = try out_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(out_abs);
        const outside_xdna = try std.fs.path.join(a, &.{ out_abs, "outside.xdna" });
        defer a.free(outside_xdna);
        const out_payload = try std.json.Stringify.valueAlloc(a, .{ .path = outside_xdna }, .{});
        defer a.free(out_payload);

        const out_r = try httpTestCall(a, io, .POST, ins_u, out_payload, &.{});
        defer {
            if (out_r.content_type) |ct| a.free(ct);
            a.free(out_r.body);
        }
        try std.testing.expectEqual(std.http.Status.forbidden, out_r.status);
        try std.testing.expect(std.mem.indexOf(u8, out_r.body, "PathOutsideModelsDir") != null);
    }

    // 5. CSRF cross-origin 403, 400 malformed JSON, 404 unknown route, 413 oversize body
    {
        const dl_u = try u.make(a, wport, "/api/download");
        defer a.free(dl_u);
        const csrf_r = try httpTestCall(a, io, .POST, dl_u, "{}", &.{
            .{ .name = "origin", .value = "https://evil.example" },
        });
        defer {
            if (csrf_r.content_type) |ct| a.free(ct);
            a.free(csrf_r.body);
        }
        try std.testing.expectEqual(std.http.Status.forbidden, csrf_r.status);

        const bad_r = try httpTestCall(a, io, .POST, dl_u, "{bad json", &.{});
        defer {
            if (bad_r.content_type) |ct| a.free(ct);
            a.free(bad_r.body);
        }
        try std.testing.expectEqual(std.http.Status.bad_request, bad_r.status);

        const nf_u = try u.make(a, wport, "/api/nope");
        defer a.free(nf_u);
        const nf_r = try httpTestCall(a, io, .GET, nf_u, null, &.{});
        defer {
            if (nf_r.content_type) |ct| a.free(ct);
            a.free(nf_r.body);
        }
        try std.testing.expectEqual(std.http.Status.not_found, nf_r.status);

        // Raw socket 413 check (>16 MiB Content-Length)
        const s = sockCreate(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
        try std.testing.expect(s != ws.INVALID_SOCKET);
        defer _ = ws.closesocket(s);
        var saddr = ws.SockAddrIn{
            .sin_family = @intCast(ws.AF_INET),
            .sin_port = ws.htons(wport),
            .sin_addr = .{ 127, 0, 0, 1 },
        };
        const conn_fn = if (comptime hrx.is_windows) struct {
            extern "ws2_32" fn connect(s: ws.SOCKET, addr: *const ws.SockAddrIn, namelen: i32) callconv(.winapi) i32;
        }.connect else struct {
            extern "c" fn connect(s: c_int, addr: *const ws.SockAddrIn, namelen: u32) c_int;
        }.connect;
        try std.testing.expectEqual(@as(i32, 0), @as(i32, @intCast(conn_fn(s, &saddr, @sizeOf(ws.SockAddrIn)))));
        try std.testing.expect(sendAll(s, "POST /api/download HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 20000000\r\n\r\n"));
        var rbuf: [512]u8 = undefined;
        const rn = sockRecv(s, &rbuf, rbuf.len, 0);
        try std.testing.expect(rn > 0);
        try std.testing.expect(std.mem.indexOf(u8, rbuf[0..@intCast(rn)], "413 Payload Too Large") != null);
    }

    // 6. POST /api/download -> 202 + GET /api/jobs completes
    {
        const dl_u = try u.make(a, wport, "/api/download");
        defer a.free(dl_u);
        const target = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/fetched.xdna", .{dl_port});
        defer a.free(target);
        const body = try std.json.Stringify.valueAlloc(a, .{
            .source = "url",
            .url = target,
            .filename = "fetched.xdna",
        }, .{});
        defer a.free(body);

        const r = try httpTestCall(a, io, .POST, dl_u, body, &.{});
        defer {
            if (r.content_type) |ct| a.free(ct);
            a.free(r.body);
        }
        try std.testing.expectEqual(std.http.Status.accepted, r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"job_id\"") != null);

        const jobs_u = try u.make(a, wport, "/api/jobs");
        defer a.free(jobs_u);
        var ok = false;
        for (0..100) |_| {
            const jr = try httpTestCall(a, io, .GET, jobs_u, null, &.{});
            const has_succ = std.mem.indexOf(u8, jr.body, "\"succeeded\"") != null and
                std.mem.indexOf(u8, jr.body, "fetched.xdna") != null;
            if (jr.content_type) |ct| a.free(ct);
            a.free(jr.body);
            if (has_succ) {
                ok = true;
                break;
            }
            io.sleep(.fromMilliseconds(20), .awake) catch {};
        }
        try std.testing.expect(ok);
    }

    // 7. Server lifecycle + JSON & SSE /api/chat proxy (Linux)
    if (comptime hrx.is_linux) {
        const tpl_path = try std.fs.path.join(a, &.{ tmp_abs, "demo.xdna" });
        defer a.free(tpl_path);

        // Mock trihelix inference server supporting /health, JSON chat, and SSE streaming
        const mock_srv_py =
            "#!/bin/sh\n" ++
            "exec python3 -u -c '\n" ++
            "import http.server, json, signal, sys\n" ++
            "port = int(sys.argv[3])\n" ++
            "host = sys.argv[4]\n" ++
            "class H(http.server.BaseHTTPRequestHandler):\n" ++
            "    def do_GET(self):\n" ++
            "        self.send_response(200)\n" ++
            "        self.send_header(\"Content-Type\", \"application/json\")\n" ++
            "        self.end_headers()\n" ++
            "        self.wfile.write(b\"{\\\"status\\\":\\\"ok\\\"}\")\n" ++
            "    def do_POST(self):\n" ++
            "        n = int(self.headers.get(\"Content-Length\", \"0\"))\n" ++
            "        req = json.loads(self.rfile.read(n).decode())\n" ++
            "        if req.get(\"stream\"):\n" ++
            "            self.send_response(200)\n" ++
            "            self.send_header(\"Content-Type\", \"text/event-stream\")\n" ++
            "            self.end_headers()\n" ++
            "            self.wfile.write(b\"data: {\\\"choices\\\":[{\\\"delta\\\":{\\\"content\\\":\\\"hi\\\"}}]}\\n\\n\")\n" ++
            "            self.wfile.write(b\"data: [DONE]\\n\\n\")\n" ++
            "            self.wfile.flush()\n" ++
            "        else:\n" ++
            "            self.send_response(200)\n" ++
            "            self.send_header(\"Content-Type\", \"application/json\")\n" ++
            "            self.end_headers()\n" ++
            "            self.wfile.write(b\"{\\\"choices\\\":[{\\\"message\\\":{\\\"content\\\":\\\"pong\\\"}}]}\")\n" ++
            "    def log_message(self, *a): pass\n" ++
            "srv = http.server.HTTPServer((host, port), H)\n" ++
            "print(\"mock-trihelix-ready\", flush=True)\n" ++
            "signal.signal(signal.SIGTERM, lambda s,f: sys.exit(0))\n" ++
            "srv.serve_forever()\n" ++
            "' \"$@\"\n";
        {
            var ms = try tmp.dir.createFile(io, "mock-trihelix.sh", .{ .permissions = .fromMode(0o755) });
            defer ms.close(io);
            try ms.writeStreamingAll(io, mock_srv_py);
        }
        const ms_z = try std.fs.path.joinZ(a, &.{ tmp_abs, "mock-trihelix.sh" });
        defer a.free(ms_z);
        testSetEnv("TRIHELIX_BIN", ms_z);
        defer testSetEnv("TRIHELIX_BIN", null);

        var pprobe = try (std.Io.net.IpAddress{ .ip4 = .loopback(0) }).listen(io, .{ .reuse_address = true });
        const inf_port = pprobe.socket.address.getPort();
        pprobe.deinit(io);

        const start_u = try u.make(a, wport, "/api/server/start");
        defer a.free(start_u);
        const start_body = try std.json.Stringify.valueAlloc(a, .{
            .serve_cmd = "serve-cascade3",
            .model_path = tpl_path,
            .host = "127.0.0.1",
            .port = inf_port,
            .no_npu = true,
        }, .{});
        defer a.free(start_body);

        const sr = try httpTestCall(a, io, .POST, start_u, start_body, &.{});
        defer {
            if (sr.content_type) |ct| a.free(ct);
            a.free(sr.body);
        }
        try std.testing.expectEqual(std.http.Status.accepted, sr.status);

        // Wait until /api/server/logs reports health_ok=true
        const logs_u = try u.make(a, wport, "/api/server/logs");
        defer a.free(logs_u);
        var srv_ready = false;
        for (0..100) |_| {
            const lr = try httpTestCall(a, io, .GET, logs_u, null, &.{});
            const is_ok = std.mem.indexOf(u8, lr.body, "\"health_ok\":true") != null and
                std.mem.indexOf(u8, lr.body, "mock-trihelix-ready") != null;
            if (lr.content_type) |ct| a.free(ct);
            a.free(lr.body);
            if (is_ok) {
                srv_ready = true;
                break;
            }
            io.sleep(.fromMilliseconds(30), .awake) catch {};
        }
        try std.testing.expect(srv_ready);

        // Non-streaming JSON /api/chat
        const chat_u = try u.make(a, wport, "/api/chat");
        defer a.free(chat_u);
        const cr_json = try httpTestCall(a, io, .POST, chat_u, "{\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":false}", &.{});
        defer {
            if (cr_json.content_type) |ct| a.free(ct);
            a.free(cr_json.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, cr_json.status);
        try std.testing.expect(std.mem.indexOf(u8, cr_json.body, "pong") != null);

        // Streaming SSE /api/chat
        const cr_sse = try httpTestCall(a, io, .POST, chat_u, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}", &.{});
        defer {
            if (cr_sse.content_type) |ct| a.free(ct);
            a.free(cr_sse.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, cr_sse.status);
        try std.testing.expect(cr_sse.content_type != null and containsIgnoreCase(cr_sse.content_type.?, "text/event-stream"));
        try std.testing.expect(std.mem.indexOf(u8, cr_sse.body, "data: [DONE]") != null);

        // Stop server cleanly
        const stop_u = try u.make(a, wport, "/api/server/stop");
        defer a.free(stop_u);
        const stop_r = try httpTestCall(a, io, .POST, stop_u, "{}", &.{});
        defer {
            if (stop_r.content_type) |ct| a.free(ct);
            a.free(stop_r.body);
        }
        try std.testing.expectEqual(std.http.Status.ok, stop_r.status);
        try std.testing.expect(std.mem.indexOf(u8, stop_r.body, "\"stopped\"") != null);
    }
}

test "splitRequestTarget preserves query string for music audio proxy" {
    const s1 = splitRequestTarget("/api/music/audio?id=7&t=12345");
    try std.testing.expectEqualStrings("/api/music/audio", s1.path);
    try std.testing.expectEqualStrings("id=7&t=12345", s1.query);

    const s2 = splitRequestTarget("/api/music/audio");
    try std.testing.expectEqualStrings("/api/music/audio", s2.path);
    try std.testing.expectEqualStrings("", s2.query);
}
