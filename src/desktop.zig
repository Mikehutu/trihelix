//! `desktop` — Thin Native Desktop Shell for TriHelix Studio (`trihelix ui` / `trihelix-desktop.exe`).
//!
//! On Windows 11/10:
//!   - Pure-Zig Win32 window + native Edge WebView2 (zero Electron, zero Node, zero external DLLs)
//!   - Loads `WebView2Loader.dll` if present OR directly discovers Windows 11's installed
//!     `EmbeddedBrowserWebView.dll` via registry/EdgeWebView path (`CreateWebViewEnvironmentWithOptionsInternal`)
//!   - Single-instance named mutex (re-focuses existing window on relaunch)
//!   - Immersive dark titlebar (`DwmSetWindowAttribute`) + obsidian background brush (no white flash)
//!   - System tray icon (`Shell_NotifyIconW`) with quick actions: Open Studio, Open in Browser,
//!     Copy Local API URL (`http://127.0.0.1:9999/v1`), Stop Active Model, Quit TriHelix
//!   - Embeds `webui.WebUiServer` directly in-process and cleanly stops active model servers on exit
//!
//! On Linux:
//!   - Starts embedded `webui.WebUiServer` with automatic free-port fallback and opens browser.

const std = @import("std");
const hrx = @import("hrx.zig");
const webui = @import("webui.zig");
const process_mgr = @import("process_mgr.zig");

pub const DEFAULT_DESKTOP_PORT: u16 = 8095;
pub const LOCAL_API_URL: []const u8 = "http://127.0.0.1:9999/v1";

fn probeConnect50ms(port: u16) bool {
    if (comptime hrx.is_windows) {
        const ws = struct {
            const SOCKET = usize;
            const INVALID_SOCKET: SOCKET = std.math.maxInt(SOCKET);
            const AF_INET: i32 = 2;
            const SOCK_STREAM: i32 = 1;
            const IPPROTO_TCP: i32 = 6;
            const FIONBIO: i32 = @bitCast(@as(u32, 0x8004667E));
            const SOL_SOCKET: i32 = 0xFFFF;
            const SO_ERROR: i32 = 0x1007;
            const SockAddrIn = extern struct {
                sin_family: u16,
                sin_port: u16,
                sin_addr: [4]u8,
                sin_zero: [8]u8 = @splat(0),
            };
            const FdSet = extern struct { fd_count: u32, fd_array: [64]SOCKET };
            const TimeVal = extern struct { tv_sec: i32, tv_usec: i32 };
            extern "ws2_32" fn socket(af: i32, st: i32, proto: i32) callconv(.winapi) SOCKET;
            extern "ws2_32" fn ioctlsocket(s: SOCKET, cmd: i32, argp: *u32) callconv(.winapi) i32;
            extern "ws2_32" fn connect(s: SOCKET, addr: *const SockAddrIn, namelen: i32) callconv(.winapi) i32;
            extern "ws2_32" fn select(nfds: i32, readfds: ?*FdSet, writefds: ?*FdSet, exceptfds: ?*FdSet, timeout: ?*const TimeVal) callconv(.winapi) i32;
            extern "ws2_32" fn getsockopt(s: SOCKET, level: i32, optname: i32, optval: [*]u8, optlen: *i32) callconv(.winapi) i32;
            extern "ws2_32" fn closesocket(s: SOCKET) callconv(.winapi) i32;
            extern "ws2_32" fn htons(hostshort: u16) callconv(.winapi) u16;
        };
        const s = ws.socket(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
        if (s == ws.INVALID_SOCKET) return false;
        defer _ = ws.closesocket(s);

        var nonblock: u32 = 1;
        if (ws.ioctlsocket(s, ws.FIONBIO, &nonblock) != 0) return false;
        const addr = ws.SockAddrIn{
            .sin_family = @intCast(ws.AF_INET),
            .sin_port = ws.htons(port),
            .sin_addr = .{ 127, 0, 0, 1 },
        };
        if (ws.connect(s, &addr, @sizeOf(ws.SockAddrIn)) == 0) return true;

        var wfds = ws.FdSet{ .fd_count = 1, .fd_array = @splat(0) };
        wfds.fd_array[0] = s;
        var efds = ws.FdSet{ .fd_count = 1, .fd_array = @splat(0) };
        efds.fd_array[0] = s;
        var tv = ws.TimeVal{ .tv_sec = 0, .tv_usec = 50_000 };
        if (ws.select(0, null, &wfds, &efds, &tv) <= 0 or wfds.fd_count == 0) return false;

        var so_err: i32 = -1;
        var optlen: i32 = @sizeOf(i32);
        if (ws.getsockopt(s, ws.SOL_SOCKET, ws.SO_ERROR, std.mem.asBytes(&so_err).ptr, &optlen) != 0) return false;
        return so_err == 0;
    } else if (comptime hrx.is_linux) {
        const psx = struct {
            const AF_INET: c_int = 2;
            const SOCK_STREAM_NONBLOCK: c_int = 1 | @as(c_int, std.posix.SOCK.NONBLOCK);
            const IPPROTO_TCP: c_int = 6;
            const SOL_SOCKET: c_int = std.posix.SOL.SOCKET;
            const SO_ERROR: c_int = std.posix.SO.ERROR;
            const POLLOUT: i16 = std.posix.POLL.OUT;
            const SockAddrIn = extern struct {
                sin_family: u16,
                sin_port: u16,
                sin_addr: [4]u8,
                sin_zero: [8]u8 = @splat(0),
            };
            const PollFd = extern struct { fd: c_int, events: i16, revents: i16 };
            extern "c" fn socket(af: c_int, st: c_int, proto: c_int) c_int;
            extern "c" fn connect(s: c_int, addr: *const SockAddrIn, namelen: u32) c_int;
            extern "c" fn poll(fds: [*]PollFd, nfds: c_ulong, timeout: c_int) c_int;
            extern "c" fn getsockopt(s: c_int, level: c_int, optname: c_int, optval: *anyopaque, optlen: *u32) c_int;
            extern "c" fn close(fd: c_int) c_int;
        };
        const s = psx.socket(psx.AF_INET, psx.SOCK_STREAM_NONBLOCK, psx.IPPROTO_TCP);
        if (s < 0) return false;
        defer _ = psx.close(s);

        const addr = psx.SockAddrIn{
            .sin_family = @intCast(psx.AF_INET),
            .sin_port = std.mem.nativeToBig(u16, port),
            .sin_addr = .{ 127, 0, 0, 1 },
        };
        if (psx.connect(s, &addr, @sizeOf(psx.SockAddrIn)) == 0) return true;

        var pfd = [1]psx.PollFd{.{ .fd = s, .events = psx.POLLOUT, .revents = 0 }};
        if (psx.poll(&pfd, 1, 50) <= 0 or (pfd[0].revents & psx.POLLOUT) == 0) return false;

        var so_err: i32 = -1;
        var optlen: u32 = @sizeOf(i32);
        if (psx.getsockopt(s, psx.SOL_SOCKET, psx.SO_ERROR, &so_err, &optlen) != 0) return false;
        return so_err == 0;
    }
    return false;
}

fn isPortListeningFast(io: std.Io, port: u16) bool {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    if (addr.listen(io, .{ .reuse_address = false })) |srv_val| {
        var srv = srv_val;
        srv.deinit(io);
        return false;
    } else |err| {
        if (err == error.AddressInUse) {
            return probeConnect50ms(port);
        }
        return false;
    }
}

pub fn resolveLiveApiUrl(
    buf: *[96]u8,
    srv_opt: ?*webui.WebUiServer,
    allocator_opt: ?std.mem.Allocator,
    io_opt: ?std.Io,
) []const u8 {
    if (srv_opt) |srv| {
        if (allocator_opt) |alloc| {
            if (srv.server_mgr.getStatus(alloc)) |st_val| {
                var st = st_val;
                defer st.deinit(alloc);
                if (st.state != .stopped and st.state != .crashed and st.port > 0) {
                    return std.fmt.bufPrint(buf, "http://127.0.0.1:{d}/v1", .{st.port}) catch LOCAL_API_URL;
                }
            } else |_| {}
        }
    }
    if (io_opt) |io| {
        var cand: u16 = 9999;
        while (cand >= 9975) : (cand -= 1) {
            if (isPortListeningFast(io, cand)) {
                return std.fmt.bufPrint(buf, "http://127.0.0.1:{d}/v1", .{cand}) catch LOCAL_API_URL;
            }
        }
    }
    return LOCAL_API_URL;
}

pub const DesktopOptions = struct {
    port: u16 = DEFAULT_DESKTOP_PORT,
    port_explicit: bool = false,
    smoke_ms: u32 = 0,
    no_single_instance: bool = false,
};

pub fn parseDesktopArgs(args: []const []const u8) !DesktopOptions {
    var opts: DesktopOptions = .{};
    var env_buf: [64]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_WEB_PORT", &env_buf)) |pstr| {
        if (std.fmt.parseInt(u16, pstr, 10)) |p| {
            if (p > 0) opts.port = p;
        } else |_| {}
    }

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--port") and i + 1 < args.len) {
            i += 1;
            opts.port = try std.fmt.parseInt(u16, args[i], 10);
            opts.port_explicit = true;
        } else if (std.mem.eql(u8, arg, "--smoke-ms") and i + 1 < args.len) {
            i += 1;
            opts.smoke_ms = try std.fmt.parseInt(u32, args[i], 10);
            opts.no_single_instance = true;
        } else if (std.mem.eql(u8, arg, "--allow-multiple")) {
            opts.no_single_instance = true;
        } else if (!std.mem.startsWith(u8, arg, "-")) {
            if (!opts.port_explicit) {
                if (std.fmt.parseInt(u16, arg, 10)) |p| {
                    opts.port = p;
                    opts.port_explicit = true;
                } else |_| {}
            }
        }
    }
    return opts;
}

/// Start the embedded WebUI server on loopback, automatically falling back to an
/// ephemeral free port if the default port is busy and was not explicitly pinned.
fn startEmbeddedServer(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: DesktopOptions,
) !*webui.WebUiServer {
    return webui.WebUiServer.start(allocator, io, .{
        .host = "127.0.0.1",
        .port = opts.port,
    }) catch |err| {
        if (err == error.BindFailed and !opts.port_explicit) {
            return webui.WebUiServer.start(allocator, io, .{
                .host = "127.0.0.1",
                .port = 0,
            });
        }
        return err;
    };
}

fn writeConsole(s: []const u8) void {
    if (comptime !hrx.is_supported) return;
    if (hrx.win.GetStdHandle(hrx.win.STD_OUTPUT_HANDLE)) |h| {
        var w: hrx.win.DWORD = 0;
        _ = hrx.win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
    }
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    const opts = try parseDesktopArgs(args);
    if (comptime hrx.is_windows) {
        try win_desktop.run(allocator, io, opts);
    } else {
        try linuxRun(allocator, io, opts);
    }
}

fn linuxRun(allocator: std.mem.Allocator, io: std.Io, opts: DesktopOptions) !void {
    const srv = try startEmbeddedServer(allocator, io, opts);
    defer srv.stop();

    const url = try std.fmt.allocPrint(allocator, "http://127.0.0.1:{d}/", .{srv.port()});
    defer allocator.free(url);

    var buf: [512]u8 = undefined;
    const banner = std.fmt.bufPrint(
        &buf,
        "\n====================================================================\n" ++
            "  TriHelix Desktop Studio (Linux Browser Shell)\n" ++
            "  URL        : {s}\n" ++
            "  Models Dir : {s}\n" ++
            "  Local API  : " ++ LOCAL_API_URL ++ "\n" ++
            "====================================================================\n",
        .{ url, srv.models_dir },
    ) catch "";
    writeConsole(banner);

    if (opts.smoke_ms > 0) {
        io.sleep(.fromMilliseconds(@min(opts.smoke_ms, 5000)), .awake) catch {};
        var ok_buf: [160]u8 = undefined;
        const ok_line = std.fmt.bufPrint(&ok_buf, "TRIHELIX_DESKTOP_OK webview2=linux port={d}\n", .{srv.port()}) catch "";
        writeConsole(ok_line);
        return;
    }

    if (std.process.spawn(io, .{
        .argv = &.{ "xdg-open", url },
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
    })) |_| {} else |_| {}

    while (true) {
        io.sleep(.fromMilliseconds(200), .awake) catch break;
    }
}

// =============================================================================
// Windows Native Win32 + WebView2 + System Tray Shell
// =============================================================================

const win_desktop = if (hrx.is_windows) struct {
    const W = u16;
    const HWND = ?*anyopaque;
    const HINSTANCE = ?*anyopaque;
    const HMODULE = ?*anyopaque;
    const HICON = ?*anyopaque;
    const HCURSOR = ?*anyopaque;
    const HBRUSH = ?*anyopaque;
    const HMENU = ?*anyopaque;
    const HANDLE = ?*anyopaque;
    const HKEY = ?*anyopaque;
    const ATOM = u16;
    const BOOL = i32;
    const UINT = u32;
    const DWORD = u32;
    const WPARAM = usize;
    const LPARAM = isize;
    const LRESULT = isize;
    const HRESULT = i32;
    const ULONG = u32;

    const S_OK: HRESULT = 0;
    const E_NOINTERFACE: HRESULT = @bitCast(@as(u32, 0x80004002));
    const ERROR_ALREADY_EXISTS: DWORD = 183;

    const CS_HREDRAW: UINT = 0x0002;
    const CS_VREDRAW: UINT = 0x0001;

    const WS_OVERLAPPEDWINDOW: DWORD = 0x00CF0000;
    const WS_CLIPCHILDREN: DWORD = 0x02000000;
    const WS_EX_APPWINDOW: DWORD = 0x00040000;

    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;

    const WM_DESTROY: UINT = 0x0002;
    const WM_MOVE: UINT = 0x0003;
    const WM_SIZE: UINT = 0x0005;
    const WM_CLOSE: UINT = 0x0010;
    const WM_GETMINMAXINFO: UINT = 0x0024;
    const WM_COMMAND: UINT = 0x0111;
    const WM_TIMER: UINT = 0x0113;
    const WM_LBUTTONUP: UINT = 0x0202;
    const WM_LBUTTONDBLCLK: UINT = 0x0203;
    const WM_RBUTTONUP: UINT = 0x0205;
    const WM_MOVING: UINT = 0x0216;
    const WM_APP: UINT = 0x8000;
    const WM_APP_TRAY: UINT = WM_APP + 1;

    const TIMER_SMOKE_EXIT: usize = 1001;

    const SPI_GETWORKAREA: UINT = 0x0030;
    const DWMWA_USE_IMMERSIVE_DARK_MODE: DWORD = 20;
    const DWMWA_CAPTION_COLOR: DWORD = 35;

    const NIM_ADD: DWORD = 0x00000000;
    const NIM_DELETE: DWORD = 0x00000002;
    const NIF_MESSAGE: UINT = 0x00000001;
    const NIF_ICON: UINT = 0x00000002;
    const NIF_TIP: UINT = 0x00000004;

    const MF_STRING: UINT = 0x00000000;
    const MF_SEPARATOR: UINT = 0x00000800;
    const TPM_RIGHTBUTTON: UINT = 0x0002;
    const TPM_BOTTOMALIGN: UINT = 0x0020;

    const IDM_OPEN: usize = 2001;
    const IDM_BROWSER: usize = 2002;
    const IDM_COPY_API: usize = 2003;
    const IDM_STOP_MODEL: usize = 2004;
    const IDM_HIDE: usize = 2005;
    const IDM_QUIT: usize = 2006;

    const CF_UNICODETEXT: UINT = 13;
    const GMEM_MOVEABLE: UINT = 0x0002;

    const HKEY_CURRENT_USER: HKEY = @ptrFromInt(0x80000001);
    const HKEY_LOCAL_MACHINE: HKEY = @ptrFromInt(0x80000002);
    const KEY_READ: DWORD = 0x20019;
    const REG_SZ: DWORD = 1;

    const IDI_APP_ICON: [*:0]const W = @ptrFromInt(100);
    const IDI_APPLICATION: [*:0]const W = @ptrFromInt(32512);
    const IDC_ARROW: [*:0]const W = @ptrFromInt(32512);
    const IMAGE_ICON: UINT = 1;
    const LR_DEFAULTSIZE: UINT = 0x0040;
    const SM_CXSMICON: i32 = 49;
    const SM_CYSMICON: i32 = 50;

    const RECT = extern struct {
        left: i32 = 0,
        top: i32 = 0,
        right: i32 = 0,
        bottom: i32 = 0,
    };

    const POINT = extern struct {
        x: i32 = 0,
        y: i32 = 0,
    };

    const MINMAXINFO = extern struct {
        ptReserved: POINT,
        ptMaxSize: POINT,
        ptMaxPosition: POINT,
        ptMinTrackSize: POINT,
        ptMaxTrackSize: POINT,
    };

    const MSG = extern struct {
        hwnd: HWND,
        message: UINT,
        wParam: WPARAM,
        lParam: LPARAM,
        time: DWORD,
        pt: POINT,
    };

    const WNDPROC = *const fn (HWND, UINT, WPARAM, LPARAM) callconv(.winapi) LRESULT;

    const WNDCLASSEXW = extern struct {
        cbSize: UINT = @sizeOf(WNDCLASSEXW),
        style: UINT = 0,
        lpfnWndProc: WNDPROC,
        cbClsExtra: i32 = 0,
        cbWndExtra: i32 = 0,
        hInstance: HINSTANCE = null,
        hIcon: HICON = null,
        hCursor: HCURSOR = null,
        hbrBackground: HBRUSH = null,
        lpszMenuName: ?[*:0]const W = null,
        lpszClassName: [*:0]const W,
        hIconSm: HICON = null,
    };

    const NOTIFYICONDATAW = extern struct {
        cbSize: DWORD = @sizeOf(NOTIFYICONDATAW),
        hWnd: HWND = null,
        uID: UINT = 1,
        uFlags: UINT = 0,
        uCallbackMessage: UINT = 0,
        hIcon: HICON = null,
        szTip: [128]W = @splat(0),
        dwState: DWORD = 0,
        dwStateMask: DWORD = 0,
        szInfo: [256]W = @splat(0),
        uTimeoutOrVersion: UINT = 0,
        szInfoTitle: [64]W = @splat(0),
        dwInfoFlags: DWORD = 0,
        guidItem: [16]u8 = @splat(0),
        hBalloonIcon: HICON = null,
    };

    const GUID = extern struct {
        Data1: u32,
        Data2: u16,
        Data3: u16,
        Data4: [8]u8,
    };

    const WIN32_FIND_DATAW = extern struct {
        dwFileAttributes: DWORD,
        ftCreationTime: [2]DWORD,
        ftLastAccessTime: [2]DWORD,
        ftLastWriteTime: [2]DWORD,
        nFileSizeHigh: DWORD,
        nFileSizeLow: DWORD,
        dwReserved0: DWORD,
        dwReserved1: DWORD,
        cFileName: [260]W,
        cAlternateFileName: [14]W,
    };

    const FILE_ATTRIBUTE_DIRECTORY: DWORD = 0x10;
    const INVALID_FILE_ATTRIBUTES: DWORD = 0xFFFFFFFF;

    // Win32 imports
    extern "kernel32" fn GetModuleHandleW(lpModuleName: ?[*:0]const W) callconv(.winapi) HMODULE;
    extern "kernel32" fn CreateMutexW(lpMutexAttributes: ?*anyopaque, bInitialOwner: BOOL, lpName: [*:0]const W) callconv(.winapi) HANDLE;
    extern "kernel32" fn GetLastError() callconv(.winapi) DWORD;
    extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn LoadLibraryW(lpLibFileName: [*:0]const W) callconv(.winapi) HMODULE;
    extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) HMODULE;
    extern "kernel32" fn GetProcAddress(hModule: HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GetFileAttributesW(lpFileName: [*:0]const W) callconv(.winapi) DWORD;
    extern "kernel32" fn FindFirstFileW(lpFileName: [*:0]const W, lpFindFileData: *WIN32_FIND_DATAW) callconv(.winapi) HANDLE;
    extern "kernel32" fn FindNextFileW(hFindFile: HANDLE, lpFindFileData: *WIN32_FIND_DATAW) callconv(.winapi) BOOL;
    extern "kernel32" fn FindClose(hFindFile: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn GlobalAlloc(uFlags: UINT, dwBytes: usize) callconv(.winapi) HANDLE;
    extern "kernel32" fn GlobalLock(hMem: HANDLE) callconv(.winapi) ?*anyopaque;
    extern "kernel32" fn GlobalUnlock(hMem: HANDLE) callconv(.winapi) BOOL;
    extern "kernel32" fn GetEnvironmentVariableW(lpName: [*:0]const W, lpBuffer: [*]W, nSize: DWORD) callconv(.winapi) DWORD;
    extern "kernel32" fn CreateDirectoryW(lpPathName: [*:0]const W, lpSecurityAttributes: ?*anyopaque) callconv(.winapi) BOOL;

    extern "user32" fn RegisterClassExW(lpwcx: *const WNDCLASSEXW) callconv(.winapi) ATOM;
    extern "user32" fn CreateWindowExW(
        dwExStyle: DWORD,
        lpClassName: [*:0]const W,
        lpWindowName: [*:0]const W,
        dwStyle: DWORD,
        X: i32,
        Y: i32,
        nWidth: i32,
        nHeight: i32,
        hWndParent: HWND,
        hMenu: HMENU,
        hInstance: HINSTANCE,
        lpParam: ?*anyopaque,
    ) callconv(.winapi) HWND;
    extern "user32" fn FindWindowW(lpClassName: ?[*:0]const W, lpWindowName: ?[*:0]const W) callconv(.winapi) HWND;
    extern "user32" fn ShowWindow(hWnd: HWND, nCmdShow: i32) callconv(.winapi) BOOL;
    extern "user32" fn UpdateWindow(hWnd: HWND) callconv(.winapi) BOOL;
    extern "user32" fn DestroyWindow(hWnd: HWND) callconv(.winapi) BOOL;
    extern "user32" fn SetForegroundWindow(hWnd: HWND) callconv(.winapi) BOOL;
    extern "user32" fn GetClientRect(hWnd: HWND, lpRect: *RECT) callconv(.winapi) BOOL;
    extern "user32" fn SystemParametersInfoW(uiAction: UINT, uiParam: UINT, pvParam: ?*anyopaque, fWinIni: UINT) callconv(.winapi) BOOL;
    extern "user32" fn LoadIconW(hInstance: HINSTANCE, lpIconName: [*:0]const W) callconv(.winapi) HICON;
    extern "user32" fn LoadImageW(hInst: HINSTANCE, name: [*:0]const W, img_type: UINT, cx: i32, cy: i32, fuLoad: UINT) callconv(.winapi) HANDLE;
    extern "user32" fn GetSystemMetrics(nIndex: i32) callconv(.winapi) i32;
    extern "user32" fn LoadCursorW(hInstance: HINSTANCE, lpCursorName: [*:0]const W) callconv(.winapi) HCURSOR;
    extern "user32" fn DefWindowProcW(hWnd: HWND, Msg: UINT, wParam: WPARAM, lParam: LPARAM) callconv(.winapi) LRESULT;
    extern "user32" fn GetMessageW(lpMsg: *MSG, hWnd: HWND, wMsgFilterMin: UINT, wMsgFilterMax: UINT) callconv(.winapi) BOOL;
    extern "user32" fn TranslateMessage(lpMsg: *const MSG) callconv(.winapi) BOOL;
    extern "user32" fn DispatchMessageW(lpMsg: *const MSG) callconv(.winapi) LRESULT;
    extern "user32" fn PostQuitMessage(nExitCode: i32) callconv(.winapi) void;
    extern "user32" fn SetTimer(hWnd: HWND, nIDEvent: usize, uElapse: UINT, lpTimerFunc: ?*anyopaque) callconv(.winapi) usize;
    extern "user32" fn KillTimer(hWnd: HWND, uIDEvent: usize) callconv(.winapi) BOOL;
    extern "user32" fn CreatePopupMenu() callconv(.winapi) HMENU;
    extern "user32" fn AppendMenuW(hMenu: HMENU, uFlags: UINT, uIDNewItem: usize, lpNewItem: ?[*:0]const W) callconv(.winapi) BOOL;
    extern "user32" fn TrackPopupMenu(hMenu: HMENU, uFlags: UINT, x: i32, y: i32, nReserved: i32, hWnd: HWND, prcRect: ?*const RECT) callconv(.winapi) BOOL;
    extern "user32" fn DestroyMenu(hMenu: HMENU) callconv(.winapi) BOOL;
    extern "user32" fn GetCursorPos(lpPoint: *POINT) callconv(.winapi) BOOL;
    extern "user32" fn OpenClipboard(hWndNewOwner: HWND) callconv(.winapi) BOOL;
    extern "user32" fn EmptyClipboard() callconv(.winapi) BOOL;
    extern "user32" fn SetClipboardData(uFormat: UINT, hMem: HANDLE) callconv(.winapi) HANDLE;
    extern "user32" fn CloseClipboard() callconv(.winapi) BOOL;

    extern "gdi32" fn CreateSolidBrush(color: DWORD) callconv(.winapi) HBRUSH;
    extern "gdi32" fn DeleteObject(ho: ?*anyopaque) callconv(.winapi) BOOL;

    extern "shell32" fn Shell_NotifyIconW(dwMessage: DWORD, lpData: *NOTIFYICONDATAW) callconv(.winapi) BOOL;
    extern "shell32" fn ShellExecuteW(
        hwnd: HWND,
        lpOperation: ?[*:0]const W,
        lpFile: [*:0]const W,
        lpParameters: ?[*:0]const W,
        lpDirectory: ?[*:0]const W,
        nShowCmd: i32,
    ) callconv(.winapi) HANDLE;

    extern "ole32" fn OleInitialize(pvReserved: ?*anyopaque) callconv(.winapi) HRESULT;
    extern "ole32" fn OleUninitialize() callconv(.winapi) void;

    extern "advapi32" fn RegOpenKeyExW(
        hKey: HKEY,
        lpSubKey: [*:0]const W,
        ulOptions: DWORD,
        samDesired: DWORD,
        phkResult: *HKEY,
    ) callconv(.winapi) i32;
    extern "advapi32" fn RegQueryValueExW(
        hKey: HKEY,
        lpValueName: ?[*:0]const W,
        lpReserved: ?*DWORD,
        lpType: ?*DWORD,
        lpData: ?[*]u8,
        lpcbData: ?*DWORD,
    ) callconv(.winapi) i32;
    extern "advapi32" fn RegCloseKey(hKey: HKEY) callconv(.winapi) i32;

    // =========================================================================
    // Minimal Exact WebView2 COM ABI Vtables (Windows x64 STDMETHODCALLTYPE)
    // =========================================================================

    const ICoreWebView2 = extern struct {
        lpVtbl: *const Vtbl,
        const Vtbl = extern struct {
            // IUnknown (slots 0..2)
            QueryInterface: *const fn (*ICoreWebView2, *const GUID, *?*anyopaque) callconv(.winapi) HRESULT,
            AddRef: *const fn (*ICoreWebView2) callconv(.winapi) ULONG,
            Release: *const fn (*ICoreWebView2) callconv(.winapi) ULONG,
            // ICoreWebView2 (slots 3..5)
            get_Settings: *const fn (*ICoreWebView2, *?*anyopaque) callconv(.winapi) HRESULT,
            get_Source: *const fn (*ICoreWebView2, *?[*]W) callconv(.winapi) HRESULT,
            Navigate: *const fn (*ICoreWebView2, [*:0]const W) callconv(.winapi) HRESULT,
        };
    };

    const ICoreWebView2Controller = extern struct {
        lpVtbl: *const Vtbl,
        const Vtbl = extern struct {
            // IUnknown (slots 0..2)
            QueryInterface: *const fn (*ICoreWebView2Controller, *const GUID, *?*anyopaque) callconv(.winapi) HRESULT,
            AddRef: *const fn (*ICoreWebView2Controller) callconv(.winapi) ULONG,
            Release: *const fn (*ICoreWebView2Controller) callconv(.winapi) ULONG,
            // ICoreWebView2Controller (slots 3..25, exact WebView2.h order)
            get_IsVisible: *const fn (*ICoreWebView2Controller, *BOOL) callconv(.winapi) HRESULT,
            put_IsVisible: *const fn (*ICoreWebView2Controller, BOOL) callconv(.winapi) HRESULT,
            get_Bounds: *const fn (*ICoreWebView2Controller, *RECT) callconv(.winapi) HRESULT,
            put_Bounds: *const fn (*ICoreWebView2Controller, RECT) callconv(.winapi) HRESULT,
            get_ZoomFactor: *const fn (*ICoreWebView2Controller, *f64) callconv(.winapi) HRESULT,
            put_ZoomFactor: *const fn (*ICoreWebView2Controller, f64) callconv(.winapi) HRESULT,
            add_ZoomFactorChanged: *const anyopaque,
            remove_ZoomFactorChanged: *const anyopaque,
            SetBoundsAndZoomFactor: *const anyopaque,
            MoveFocus: *const anyopaque,
            add_MoveFocusRequested: *const anyopaque,
            remove_MoveFocusRequested: *const anyopaque,
            add_GotFocus: *const anyopaque,
            remove_GotFocus: *const anyopaque,
            add_LostFocus: *const anyopaque,
            remove_LostFocus: *const anyopaque,
            add_AcceleratorKeyPressed: *const anyopaque,
            remove_AcceleratorKeyPressed: *const anyopaque,
            get_ParentWindow: *const fn (*ICoreWebView2Controller, *HWND) callconv(.winapi) HRESULT,
            put_ParentWindow: *const fn (*ICoreWebView2Controller, HWND) callconv(.winapi) HRESULT,
            NotifyParentWindowPositionChanged: *const fn (*ICoreWebView2Controller) callconv(.winapi) HRESULT,
            Close: *const fn (*ICoreWebView2Controller) callconv(.winapi) HRESULT,
            get_CoreWebView2: *const fn (*ICoreWebView2Controller, *?*ICoreWebView2) callconv(.winapi) HRESULT,
        };
    };

    const ICoreWebView2Environment = extern struct {
        lpVtbl: *const Vtbl,
        const Vtbl = extern struct {
            // IUnknown (slots 0..2)
            QueryInterface: *const fn (*ICoreWebView2Environment, *const GUID, *?*anyopaque) callconv(.winapi) HRESULT,
            AddRef: *const fn (*ICoreWebView2Environment) callconv(.winapi) ULONG,
            Release: *const fn (*ICoreWebView2Environment) callconv(.winapi) ULONG,
            // ICoreWebView2Environment (slot 3)
            CreateCoreWebView2Controller: *const fn (*ICoreWebView2Environment, HWND, *CtrlCompletedHandler) callconv(.winapi) HRESULT,
        };
    };

    const EnvCompletedHandler = extern struct {
        lpVtbl: *const Vtbl,
        ref_count: u32 = 1,

        const Vtbl = extern struct {
            QueryInterface: *const fn (*EnvCompletedHandler, *const GUID, *?*anyopaque) callconv(.winapi) HRESULT,
            AddRef: *const fn (*EnvCompletedHandler) callconv(.winapi) ULONG,
            Release: *const fn (*EnvCompletedHandler) callconv(.winapi) ULONG,
            Invoke: *const fn (*EnvCompletedHandler, HRESULT, ?*ICoreWebView2Environment) callconv(.winapi) HRESULT,
        };

        const vtbl: Vtbl = .{
            .QueryInterface = envQi,
            .AddRef = envAddRef,
            .Release = envRelease,
            .Invoke = envInvoke,
        };

        fn envQi(self: *EnvCompletedHandler, _: *const GUID, ppv: *?*anyopaque) callconv(.winapi) HRESULT {
            self.ref_count += 1;
            ppv.* = self;
            return S_OK;
        }
        fn envAddRef(self: *EnvCompletedHandler) callconv(.winapi) ULONG {
            self.ref_count += 1;
            return self.ref_count;
        }
        fn envRelease(self: *EnvCompletedHandler) callconv(.winapi) ULONG {
            if (self.ref_count > 1) self.ref_count -= 1;
            return self.ref_count;
        }
        fn envInvoke(_: *EnvCompletedHandler, res: HRESULT, env_opt: ?*ICoreWebView2Environment) callconv(.winapi) HRESULT {
            if (res < 0 or env_opt == null) {
                fallbackOpenBrowser();
                return S_OK;
            }
            const env = env_opt.?;
            _ = env.lpVtbl.AddRef(env);
            g_app.wv_env = env;
            const hr = env.lpVtbl.CreateCoreWebView2Controller(env, g_app.hwnd, &g_ctrl_handler);
            if (hr < 0) {
                fallbackOpenBrowser();
            }
            return S_OK;
        }
    };

    const CtrlCompletedHandler = extern struct {
        lpVtbl: *const Vtbl,
        ref_count: u32 = 1,

        const Vtbl = extern struct {
            QueryInterface: *const fn (*CtrlCompletedHandler, *const GUID, *?*anyopaque) callconv(.winapi) HRESULT,
            AddRef: *const fn (*CtrlCompletedHandler) callconv(.winapi) ULONG,
            Release: *const fn (*CtrlCompletedHandler) callconv(.winapi) ULONG,
            Invoke: *const fn (*CtrlCompletedHandler, HRESULT, ?*ICoreWebView2Controller) callconv(.winapi) HRESULT,
        };

        const vtbl: Vtbl = .{
            .QueryInterface = ctrlQi,
            .AddRef = ctrlAddRef,
            .Release = ctrlRelease,
            .Invoke = ctrlInvoke,
        };

        fn ctrlQi(self: *CtrlCompletedHandler, _: *const GUID, ppv: *?*anyopaque) callconv(.winapi) HRESULT {
            self.ref_count += 1;
            ppv.* = self;
            return S_OK;
        }
        fn ctrlAddRef(self: *CtrlCompletedHandler) callconv(.winapi) ULONG {
            self.ref_count += 1;
            return self.ref_count;
        }
        fn ctrlRelease(self: *CtrlCompletedHandler) callconv(.winapi) ULONG {
            if (self.ref_count > 1) self.ref_count -= 1;
            return self.ref_count;
        }
        fn ctrlInvoke(_: *CtrlCompletedHandler, res: HRESULT, ctrl_opt: ?*ICoreWebView2Controller) callconv(.winapi) HRESULT {
            if (res < 0 or ctrl_opt == null) {
                fallbackOpenBrowser();
                return S_OK;
            }
            const ctrl = ctrl_opt.?;
            _ = ctrl.lpVtbl.AddRef(ctrl);
            g_app.wv_ctrl = ctrl;

            var rc: RECT = .{};
            _ = GetClientRect(g_app.hwnd, &rc);
            _ = ctrl.lpVtbl.put_Bounds(ctrl, rc);
            _ = ctrl.lpVtbl.put_IsVisible(ctrl, 1);

            var wv: ?*ICoreWebView2 = null;
            if (ctrl.lpVtbl.get_CoreWebView2(ctrl, &wv) >= 0 and wv != null) {
                _ = wv.?.lpVtbl.AddRef(wv.?);
                g_app.wv_view = wv;
                _ = wv.?.lpVtbl.Navigate(wv.?, @ptrCast(&g_app.url_w));
                g_app.webview_ready = true;
            } else {
                fallbackOpenBrowser();
            }
            return S_OK;
        }
    };

    const CreateEnvPublicFn = *const fn (
        ?[*:0]const W,
        ?[*:0]const W,
        ?*anyopaque,
        *EnvCompletedHandler,
    ) callconv(.winapi) HRESULT;

    const CreateEnvInternalFn = *const fn (
        bool,
        i32,
        ?[*:0]const W,
        ?*anyopaque,
        *EnvCompletedHandler,
    ) callconv(.winapi) HRESULT;

    const AppState = struct {
        hwnd: HWND = null,
        srv: ?*webui.WebUiServer = null,
        allocator: ?std.mem.Allocator = null,
        io: ?std.Io = null,
        tray_added: bool = false,
        nid: NOTIFYICONDATAW = .{},
        wv_env: ?*ICoreWebView2Environment = null,
        wv_ctrl: ?*ICoreWebView2Controller = null,
        wv_view: ?*ICoreWebView2 = null,
        webview_ready: bool = false,
        fallback_opened: bool = false,
        smoke_ms: u32 = 0,
        port: u16 = 0,
        url_w: [128]W = @splat(0),
    };

    var g_app: AppState = .{};
    var g_env_handler: EnvCompletedHandler = .{ .lpVtbl = &EnvCompletedHandler.vtbl };
    var g_ctrl_handler: CtrlCompletedHandler = .{ .lpVtbl = &CtrlCompletedHandler.vtbl };

    fn litW(comptime s: []const u8) *const [s.len:0]W {
        return std.unicode.utf8ToUtf16LeStringLiteral(s);
    }

    fn utf8ToWideBuf(dst: []W, src: []const u8) usize {
        var n: usize = 0;
        for (src) |c| {
            if (n + 1 >= dst.len) break;
            dst[n] = c;
            n += 1;
        }
        if (dst.len > 0) dst[n] = 0;
        return n;
    }

    fn wideLen(buf: []const W) usize {
        var n: usize = 0;
        while (n < buf.len and buf[n] != 0) : (n += 1) {}
        return n;
    }

    fn enablePerMonitorDpi() void {
        const user32 = LoadLibraryA("user32.dll") orelse return;
        const raw = GetProcAddress(user32, "SetProcessDpiAwarenessContext") orelse return;
        const Fn = *const fn (isize) callconv(.winapi) BOOL;
        const func: Fn = @ptrCast(@alignCast(raw));
        _ = func(-4); // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
    }

    fn applyDarkTitlebar(hwnd: HWND) void {
        const dwm = LoadLibraryA("dwmapi.dll") orelse return;
        const raw = GetProcAddress(dwm, "DwmSetWindowAttribute") orelse return;
        const Fn = *const fn (HWND, DWORD, *const anyopaque, DWORD) callconv(.winapi) HRESULT;
        const func: Fn = @ptrCast(@alignCast(raw));
        const dark: BOOL = 1;
        _ = func(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, @sizeOf(BOOL));
        // #0c0e13 in COLORREF (0x00BBGGRR)
        const caption_bgr: DWORD = 0x00130E0C;
        _ = func(hwnd, DWMWA_CAPTION_COLOR, &caption_bgr, @sizeOf(DWORD));
    }

    fn openUrlInBrowser() void {
        _ = ShellExecuteW(null, litW("open"), @ptrCast(&g_app.url_w), null, null, SW_SHOW);
    }

    fn fallbackOpenBrowser() void {
        if (g_app.fallback_opened) return;
        g_app.fallback_opened = true;
        if (g_app.smoke_ms == 0) {
            openUrlInBrowser();
        }
    }

    fn copyTextToClipboard(hwnd: HWND, text: []const u8) void {
        if (OpenClipboard(hwnd) == 0) return;
        defer _ = CloseClipboard();
        _ = EmptyClipboard();
        const bytes = (text.len + 1) * @sizeOf(W);
        const hmem = GlobalAlloc(GMEM_MOVEABLE, bytes) orelse return;
        const ptr = GlobalLock(hmem) orelse return;
        const dst: [*]W = @ptrCast(@alignCast(ptr));
        for (text, 0..) |c, idx| dst[idx] = c;
        dst[text.len] = 0;
        _ = GlobalUnlock(hmem);
        _ = SetClipboardData(CF_UNICODETEXT, hmem);
    }

    fn buildUserDataDir(out: *[512]W) ?[*:0]const W {
        var base: [384]W = @splat(0);
        const n = GetEnvironmentVariableW(litW("LOCALAPPDATA"), &base, 360);
        if (n == 0 or n >= 360) return null;
        var pos: usize = 0;
        for (base[0..n]) |w| {
            out[pos] = w;
            pos += 1;
        }
        const suffix1 = "\\TriHelix";
        for (suffix1) |c| {
            out[pos] = c;
            pos += 1;
        }
        out[pos] = 0;
        _ = CreateDirectoryW(@ptrCast(out), null);

        const suffix2 = "\\webview2";
        for (suffix2) |c| {
            out[pos] = c;
            pos += 1;
        }
        out[pos] = 0;
        _ = CreateDirectoryW(@ptrCast(out), null);
        return @ptrCast(out);
    }

    fn queryEdgeWebViewVersion(root: HKEY, subkey: [*:0]const W, out: *[128]W) bool {
        var hkey: HKEY = null;
        if (RegOpenKeyExW(root, subkey, 0, KEY_READ, &hkey) != 0) return false;
        defer _ = RegCloseKey(hkey);
        var reg_type: DWORD = 0;
        var cb: DWORD = @sizeOf(@TypeOf(out.*));
        if (RegQueryValueExW(hkey, litW("pv"), null, &reg_type, @ptrCast(out), &cb) != 0) return false;
        if (reg_type != REG_SZ or cb < 4) return false;
        out[out.len - 1] = 0;
        return out[0] != 0;
    }

    fn appendWide(dst: []W, pos: *usize, src: []const W) void {
        for (src) |w| {
            if (w == 0 or pos.* + 1 >= dst.len) break;
            dst[pos.*] = w;
            pos.* += 1;
        }
        dst[pos.*] = 0;
    }

    fn appendAsciiAsWide(dst: []W, pos: *usize, src: []const u8) void {
        for (src) |c| {
            if (pos.* + 1 >= dst.len) break;
            dst[pos.*] = c;
            pos.* += 1;
        }
        dst[pos.*] = 0;
    }

    fn fileExistsW(path: [*:0]const W) bool {
        const attr = GetFileAttributesW(path);
        return attr != INVALID_FILE_ATTRIBUTES and (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
    }

    fn findEmbeddedWebViewDll(out: *[512]W) bool {
        const roots = [_]struct { key: HKEY, sub: [*:0]const W }{
            .{ .key = HKEY_LOCAL_MACHINE, .sub = litW("SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}") },
            .{ .key = HKEY_CURRENT_USER, .sub = litW("Software\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}") },
            .{ .key = HKEY_LOCAL_MACHINE, .sub = litW("SOFTWARE\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}") },
        };
        const base_dirs = [_][]const u8{
            "C:\\Program Files (x86)\\Microsoft\\EdgeWebView\\Application\\",
            "C:\\Program Files\\Microsoft\\EdgeWebView\\Application\\",
        };

        var ver: [128]W = @splat(0);
        for (roots) |r| {
            if (queryEdgeWebViewVersion(r.key, r.sub, &ver)) {
                for (base_dirs) |bd| {
                    var pos: usize = 0;
                    appendAsciiAsWide(out, &pos, bd);
                    appendWide(out, &pos, ver[0..wideLen(&ver)]);
                    appendAsciiAsWide(out, &pos, "\\EBWebView\\x64\\EmbeddedBrowserWebView.dll");
                    if (fileExistsW(@ptrCast(out))) return true;
                }
            }
        }

        // Fallback directory scan of EdgeWebView\Application\*
        for (base_dirs) |bd| {
            var pat: [512]W = @splat(0);
            var ppos: usize = 0;
            appendAsciiAsWide(&pat, &ppos, bd);
            appendAsciiAsWide(&pat, &ppos, "*");
            var fd: WIN32_FIND_DATAW = undefined;
            const hfind = FindFirstFileW(@ptrCast(&pat), &fd);
            if (@intFromPtr(hfind) == std.math.maxInt(usize) or hfind == null) continue;
            defer _ = FindClose(hfind);
            while (true) {
                if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 and fd.cFileName[0] >= '0' and fd.cFileName[0] <= '9') {
                    var pos: usize = 0;
                    appendAsciiAsWide(out, &pos, bd);
                    appendWide(out, &pos, fd.cFileName[0..wideLen(&fd.cFileName)]);
                    appendAsciiAsWide(out, &pos, "\\EBWebView\\x64\\EmbeddedBrowserWebView.dll");
                    if (fileExistsW(@ptrCast(out))) return true;
                }
                if (FindNextFileW(hfind, &fd) == 0) break;
            }
        }
        return false;
    }

    fn initWebView2() bool {
        var udd_buf: [512]W = @splat(0);
        const udd = buildUserDataDir(&udd_buf);

        // 1) Try WebView2Loader.dll if bundled alongside exe or on PATH
        if (LoadLibraryW(litW("WebView2Loader.dll"))) |mod| {
            if (GetProcAddress(mod, "CreateCoreWebView2EnvironmentWithOptions")) |raw| {
                const createFn: CreateEnvPublicFn = @ptrCast(@alignCast(raw));
                if (createFn(null, udd, null, &g_env_handler) >= 0) return true;
            }
        }

        // 2) Zero-DLL path: load Windows 11's installed EmbeddedBrowserWebView.dll directly
        var dll_path: [512]W = @splat(0);
        if (findEmbeddedWebViewDll(&dll_path)) {
            if (LoadLibraryW(@ptrCast(&dll_path))) |mod| {
                if (GetProcAddress(mod, "CreateWebViewEnvironmentWithOptionsInternal")) |raw| {
                    const createInternal: CreateEnvInternalFn = @ptrCast(@alignCast(raw));
                    // checkEdgeBrowser=true, runtimeType=0 (installed)
                    if (createInternal(true, 0, udd, null, &g_env_handler) >= 0) return true;
                }
            }
        }
        return false;
    }

    fn showTrayMenu(hwnd: HWND) void {
        const menu = CreatePopupMenu() orelse return;
        defer _ = DestroyMenu(menu);
        var url_buf: [96]u8 = undefined;
        const live_url = resolveLiveApiUrl(&url_buf, g_app.srv, g_app.allocator, g_app.io);
        const host_port = if (std.mem.startsWith(u8, live_url, "http://")) live_url["http://".len..] else live_url;
        var label_ascii_buf: [140]u8 = undefined;
        const label_ascii = std.fmt.bufPrint(&label_ascii_buf, "Copy Local API URL ({s})", .{host_port}) catch "Copy Local API URL (127.0.0.1:9999/v1)";
        var label_w: [144]W = @splat(0);
        _ = utf8ToWideBuf(&label_w, label_ascii);

        _ = AppendMenuW(menu, MF_STRING, IDM_OPEN, litW("Open TriHelix Studio"));
        _ = AppendMenuW(menu, MF_STRING, IDM_BROWSER, litW("Open in Browser"));
        _ = AppendMenuW(menu, MF_STRING, IDM_COPY_API, @ptrCast(&label_w));
        _ = AppendMenuW(menu, MF_STRING, IDM_STOP_MODEL, litW("Stop Active Model Server"));
        _ = AppendMenuW(menu, MF_STRING, IDM_HIDE, litW("Minimize to Tray"));
        _ = AppendMenuW(menu, MF_SEPARATOR, 0, null);
        _ = AppendMenuW(menu, MF_STRING, IDM_QUIT, litW("Quit TriHelix"));

        var pt: POINT = .{};
        _ = GetCursorPos(&pt);
        _ = SetForegroundWindow(hwnd);
        _ = TrackPopupMenu(menu, TPM_RIGHTBUTTON | TPM_BOTTOMALIGN, pt.x, pt.y, 0, hwnd, null);
    }

    fn addTrayIcon(hwnd: HWND, icon: HICON) void {
        g_app.nid = .{
            .cbSize = @sizeOf(NOTIFYICONDATAW),
            .hWnd = hwnd,
            .uID = 1,
            .uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP,
            .uCallbackMessage = WM_APP_TRAY,
            .hIcon = icon,
        };
        _ = utf8ToWideBuf(&g_app.nid.szTip, "TriHelix Studio — Local AI Engine");
        if (Shell_NotifyIconW(NIM_ADD, &g_app.nid) != 0) {
            g_app.tray_added = true;
        }
    }

    fn removeTrayIcon() void {
        if (g_app.tray_added) {
            _ = Shell_NotifyIconW(NIM_DELETE, &g_app.nid);
            g_app.tray_added = false;
        }
    }

    fn cleanupWebView() void {
        if (g_app.wv_view) |v| {
            _ = v.lpVtbl.Release(v);
            g_app.wv_view = null;
        }
        if (g_app.wv_ctrl) |c| {
            _ = c.lpVtbl.Close(c);
            _ = c.lpVtbl.Release(c);
            g_app.wv_ctrl = null;
        }
        if (g_app.wv_env) |e| {
            _ = e.lpVtbl.Release(e);
            g_app.wv_env = null;
        }
    }

    fn wndProc(hwnd: HWND, msg: UINT, wparam: WPARAM, lparam: LPARAM) callconv(.winapi) LRESULT {
        switch (msg) {
            WM_SIZE => {
                if (g_app.wv_ctrl) |ctrl| {
                    var rc: RECT = .{};
                    _ = GetClientRect(hwnd, &rc);
                    _ = ctrl.lpVtbl.put_Bounds(ctrl, rc);
                }
                return 0;
            },
            WM_MOVE, WM_MOVING => {
                if (g_app.wv_ctrl) |ctrl| {
                    _ = ctrl.lpVtbl.NotifyParentWindowPositionChanged(ctrl);
                }
                return 0;
            },
            WM_GETMINMAXINFO => {
                const mmi: *MINMAXINFO = @ptrFromInt(@as(usize, @bitCast(lparam)));
                mmi.ptMinTrackSize.x = 840;
                mmi.ptMinTrackSize.y = 560;
                return 0;
            },
            WM_APP_TRAY => {
                const ev: UINT = @intCast(lparam & 0xFFFF);
                if (ev == WM_LBUTTONUP or ev == WM_LBUTTONDBLCLK) {
                    _ = ShowWindow(hwnd, SW_SHOW);
                    _ = ShowWindow(hwnd, SW_RESTORE);
                    _ = SetForegroundWindow(hwnd);
                } else if (ev == WM_RBUTTONUP) {
                    showTrayMenu(hwnd);
                }
                return 0;
            },
            WM_COMMAND => {
                const cmd_id: usize = wparam & 0xFFFF;
                switch (cmd_id) {
                    IDM_OPEN => {
                        _ = ShowWindow(hwnd, SW_SHOW);
                        _ = ShowWindow(hwnd, SW_RESTORE);
                        _ = SetForegroundWindow(hwnd);
                    },
                    IDM_BROWSER => openUrlInBrowser(),
                    IDM_COPY_API => {
                        var url_buf: [96]u8 = undefined;
                        const live_url = resolveLiveApiUrl(&url_buf, g_app.srv, g_app.allocator, g_app.io);
                        copyTextToClipboard(hwnd, live_url);
                    },
                    IDM_STOP_MODEL => {
                        if (g_app.srv) |srv| srv.server_mgr.stopServer();
                    },
                    IDM_HIDE => {
                        _ = ShowWindow(hwnd, SW_HIDE);
                    },
                    IDM_QUIT => {
                        _ = DestroyWindow(hwnd);
                    },
                    else => {},
                }
                return 0;
            },
            WM_TIMER => {
                if (wparam == TIMER_SMOKE_EXIT) {
                    _ = KillTimer(hwnd, TIMER_SMOKE_EXIT);
                    _ = DestroyWindow(hwnd);
                    return 0;
                }
            },
            WM_CLOSE => {
                _ = DestroyWindow(hwnd);
                return 0;
            },
            WM_DESTROY => {
                removeTrayIcon();
                cleanupWebView();
                PostQuitMessage(0);
                return 0;
            },
            else => {},
        }
        return DefWindowProcW(hwnd, msg, wparam, lparam);
    }

    pub fn run(allocator: std.mem.Allocator, io: std.Io, opts: DesktopOptions) !void {
        const class_name = litW("TriHelixStudioWindowClass");
        var single_mutex: HANDLE = null;
        if (!opts.no_single_instance) {
            single_mutex = CreateMutexW(null, 1, litW("Local\\TriHelixStudioDesktopMutex"));
            if (single_mutex != null and GetLastError() == ERROR_ALREADY_EXISTS) {
                if (FindWindowW(class_name, null)) |existing| {
                    _ = ShowWindow(existing, SW_SHOW);
                    _ = ShowWindow(existing, SW_RESTORE);
                    _ = SetForegroundWindow(existing);
                }
                _ = CloseHandle(single_mutex);
                return;
            }
        }
        defer if (single_mutex != null) {
            _ = CloseHandle(single_mutex);
        };

        enablePerMonitorDpi();
        _ = OleInitialize(null);
        defer OleUninitialize();

        const srv = try startEmbeddedServer(allocator, io, opts);
        defer srv.stop();

        g_app = .{
            .srv = srv,
            .allocator = allocator,
            .io = io,
            .smoke_ms = opts.smoke_ms,
            .port = srv.port(),
        };

        var url_ascii_buf: [96]u8 = undefined;
        const url_ascii = std.fmt.bufPrint(&url_ascii_buf, "http://127.0.0.1:{d}/", .{srv.port()}) catch "http://127.0.0.1:8095/";
        _ = utf8ToWideBuf(&g_app.url_w, url_ascii);

        const hinst = GetModuleHandleW(null);
        const icon_big = LoadImageW(hinst, IDI_APP_ICON, IMAGE_ICON, 0, 0, LR_DEFAULTSIZE) orelse LoadIconW(null, IDI_APPLICATION);
        const sm_w = GetSystemMetrics(SM_CXSMICON);
        const sm_h = GetSystemMetrics(SM_CYSMICON);
        const icon_sm = LoadImageW(hinst, IDI_APP_ICON, IMAGE_ICON, if (sm_w > 0) sm_w else 16, if (sm_h > 0) sm_h else 16, 0) orelse icon_big;
        const bg_brush = CreateSolidBrush(0x00130E0C);
        defer if (bg_brush != null) {
            _ = DeleteObject(bg_brush);
        };

        const wc = WNDCLASSEXW{
            .style = CS_HREDRAW | CS_VREDRAW,
            .lpfnWndProc = wndProc,
            .hInstance = hinst,
            .hIcon = icon_big,
            .hCursor = LoadCursorW(null, IDC_ARROW),
            .hbrBackground = bg_brush,
            .lpszClassName = class_name,
            .hIconSm = icon_sm,
        };
        if (RegisterClassExW(&wc) == 0) return error.WindowClassFailed;

        var work: RECT = .{ .left = 0, .top = 0, .right = 1920, .bottom = 1080 };
        _ = SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
        const work_w = @max(work.right - work.left, 960);
        const work_h = @max(work.bottom - work.top, 640);
        const win_w: i32 = @min(1360, @divTrunc(work_w * 92, 100));
        const win_h: i32 = @min(900, @divTrunc(work_h * 92, 100));
        const x = work.left + @divTrunc(work_w - win_w, 2);
        const y = work.top + @divTrunc(work_h - win_h, 2);

        const hwnd = CreateWindowExW(
            WS_EX_APPWINDOW,
            class_name,
            litW("TriHelix Studio"),
            WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
            x,
            y,
            win_w,
            win_h,
            null,
            null,
            hinst,
            null,
        ) orelse return error.CreateWindowFailed;

        g_app.hwnd = hwnd;
        applyDarkTitlebar(hwnd);
        addTrayIcon(hwnd, icon_sm);

        _ = ShowWindow(hwnd, SW_SHOW);
        _ = UpdateWindow(hwnd);

        if (!initWebView2()) {
            fallbackOpenBrowser();
        }

        if (opts.smoke_ms > 0) {
            _ = SetTimer(hwnd, TIMER_SMOKE_EXIT, opts.smoke_ms, null);
        }

        var msg: MSG = undefined;
        while (GetMessageW(&msg, null, 0, 0) > 0) {
            _ = TranslateMessage(&msg);
            _ = DispatchMessageW(&msg);
        }

        if (opts.smoke_ms > 0) {
            var ok_buf: [160]u8 = undefined;
            const ok_line = std.fmt.bufPrint(
                &ok_buf,
                "TRIHELIX_DESKTOP_OK webview2={s} port={d}\n",
                .{ if (g_app.webview_ready) "yes" else "fallback", srv.port() },
            ) catch "";
            writeConsole(ok_line);
        }
    }
} else struct {
    pub fn run(_: std.mem.Allocator, _: std.Io, _: DesktopOptions) !void {}
};

// =============================================================================
// Unit Tests
// =============================================================================

test "parseDesktopArgs defaults and explicit flags" {
    const d = try parseDesktopArgs(&.{});
    try std.testing.expectEqual(DEFAULT_DESKTOP_PORT, d.port);
    try std.testing.expect(!d.port_explicit);
    try std.testing.expectEqual(@as(u32, 0), d.smoke_ms);

    const p = try parseDesktopArgs(&.{ "--port", "8123", "--smoke-ms", "2500" });
    try std.testing.expectEqual(@as(u16, 8123), p.port);
    try std.testing.expect(p.port_explicit);
    try std.testing.expectEqual(@as(u32, 2500), p.smoke_ms);
    try std.testing.expect(p.no_single_instance);

    const pos = try parseDesktopArgs(&.{"9010"});
    try std.testing.expectEqual(@as(u16, 9010), pos.port);
    try std.testing.expect(pos.port_explicit);
}

test "resolveLiveApiUrl falls back to LOCAL_API_URL when idle" {
    var buf: [96]u8 = undefined;
    const url = resolveLiveApiUrl(&buf, null, null, null);
    try std.testing.expectEqualStrings(LOCAL_API_URL, url);
}
