//! `tui_term` — Pure-Zig Cross-Platform Terminal Engine & Synchronized Diff Renderer.
//!
//! Zero external dependencies. Supports Windows 11 Console VT (`ENABLE_VIRTUAL_TERMINAL_PROCESSING`
//! + `ENABLE_VIRTUAL_TERMINAL_INPUT` + `SetConsoleOutputCP(65001)`) and Linux POSIX (`termios` raw
//! mode + `ioctl(TIOCGWINSZ)` + `SIGINT`/`SIGTERM`/`SIGWINCH` restore).
//!
//! Features:
//!   - Double-buffered `CellBuffer` with synchronized diff output (`\x1b[?2026h...\x1b[?2026l`).
//!   - Direct chunked stdout writes with no 4096-byte truncation cap.
//!   - Shared VT escape-sequence parser (`VtParser`) for Windows and Linux.
//!   - 24x5 cell (24x10 pixel) TrueColor `▀` TriHelix Triple-Helix emblem with graceful fallback.
//!   - Deterministic `renderToPlainBuffer` and `renderToAnsiBuffer` snapshot helpers for tests.

const std = @import("std");
const hrx = @import("hrx.zig");

// =============================================================================
// Platform Externs & Constants
// =============================================================================

const win_term = if (hrx.is_windows) struct {
    pub const STD_INPUT_HANDLE: hrx.win.DWORD = @bitCast(@as(i32, -10));
    pub const STD_OUTPUT_HANDLE: hrx.win.DWORD = hrx.win.STD_OUTPUT_HANDLE;
    pub const CP_UTF8: u32 = 65001;

    // Output console mode flags
    pub const ENABLE_PROCESSED_OUTPUT: hrx.win.DWORD = 0x0001;
    pub const ENABLE_VIRTUAL_TERMINAL_PROCESSING: hrx.win.DWORD = 0x0004;

    // Input console mode flags
    pub const ENABLE_PROCESSED_INPUT: hrx.win.DWORD = 0x0001;
    pub const ENABLE_LINE_INPUT: hrx.win.DWORD = 0x0002;
    pub const ENABLE_ECHO_INPUT: hrx.win.DWORD = 0x0004;
    pub const ENABLE_WINDOW_INPUT: hrx.win.DWORD = 0x0008;
    pub const ENABLE_MOUSE_INPUT: hrx.win.DWORD = 0x0010;
    pub const ENABLE_QUICK_EDIT_MODE: hrx.win.DWORD = 0x0040;
    pub const ENABLE_VIRTUAL_TERMINAL_INPUT: hrx.win.DWORD = 0x0200;

    pub const CTRL_C_EVENT: hrx.win.DWORD = 0;
    pub const CTRL_BREAK_EVENT: hrx.win.DWORD = 1;
    pub const CTRL_CLOSE_EVENT: hrx.win.DWORD = 2;

    pub const WAIT_OBJECT_0: hrx.win.DWORD = 0;
    pub const WAIT_FAILED: hrx.win.DWORD = 0xFFFF_FFFF;

    pub const COORD = extern struct { X: i16, Y: i16 };
    pub const SMALL_RECT = extern struct { Left: i16, Top: i16, Right: i16, Bottom: i16 };
    pub const CONSOLE_SCREEN_BUFFER_INFO = extern struct {
        dwSize: COORD,
        dwCursorPosition: COORD,
        wAttributes: u16,
        srWindow: SMALL_RECT,
        dwMaximumWindowSize: COORD,
    };

    pub const HandlerRoutine = *const fn (dwCtrlType: hrx.win.DWORD) callconv(.winapi) hrx.win.BOOL;

    pub extern "kernel32" fn GetConsoleMode(hConsoleHandle: hrx.win.HANDLE, lpMode: *hrx.win.DWORD) callconv(.winapi) hrx.win.BOOL;
    pub extern "kernel32" fn SetConsoleMode(hConsoleHandle: hrx.win.HANDLE, dwMode: hrx.win.DWORD) callconv(.winapi) hrx.win.BOOL;
    pub extern "kernel32" fn GetConsoleScreenBufferInfo(hConsoleOutput: hrx.win.HANDLE, lpConsoleScreenBufferInfo: *CONSOLE_SCREEN_BUFFER_INFO) callconv(.winapi) hrx.win.BOOL;
    pub extern "kernel32" fn GetConsoleOutputCP() callconv(.winapi) u32;
    pub extern "kernel32" fn SetConsoleOutputCP(wCodePageID: u32) callconv(.winapi) hrx.win.BOOL;
    pub extern "kernel32" fn SetConsoleCtrlHandler(HandlerRoutine_opt: ?HandlerRoutine, Add: hrx.win.BOOL) callconv(.winapi) hrx.win.BOOL;
} else struct {};

// =============================================================================
// Color, Style & Cell Types
// =============================================================================

pub const ColorMode = enum {
    truecolor,
    c256,
    mono,

    pub fn label(self: ColorMode) []const u8 {
        return switch (self) {
            .truecolor => "truecolor",
            .c256 => "256",
            .mono => "mono",
        };
    }
};

pub const ColorModeArg = enum {
    auto,
    truecolor,
    c256,
    mono,
};

pub fn parseColorModeArg(s: []const u8) ?ColorModeArg {
    if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
    if (std.ascii.eqlIgnoreCase(s, "truecolor") or std.ascii.eqlIgnoreCase(s, "24bit")) return .truecolor;
    if (std.ascii.eqlIgnoreCase(s, "256")) return .c256;
    if (std.ascii.eqlIgnoreCase(s, "mono") or std.ascii.eqlIgnoreCase(s, "none")) return .mono;
    return null;
}

pub const Rgb = struct {
    r: u8,
    g: u8,
    b: u8,

    pub fn eql(a: Rgb, b: Rgb) bool {
        return a.r == b.r and a.g == b.g and a.b == b.b;
    }
};

pub const Color = union(enum) {
    default,
    rgb: Rgb,
    idx: u8,

    pub fn fromRgb(r: u8, g: u8, b: u8) Color {
        return .{ .rgb = .{ .r = r, .g = g, .b = b } };
    }

    pub fn eql(a: Color, b: Color) bool {
        return switch (a) {
            .default => b == .default,
            .rgb => |ar| switch (b) {
                .rgb => |br| ar.eql(br),
                else => false,
            },
            .idx => |ai| switch (b) {
                .idx => |bi| ai == bi,
                else => false,
            },
        };
    }
};

pub const Palette = struct {
    pub const bg_void = Color.fromRgb(0x0B, 0x10, 0x20);
    pub const bg_card = Color.fromRgb(0x11, 0x18, 0x27);
    pub const bg_inset = Color.fromRgb(0x08, 0x0C, 0x18);
    pub const bg_select = Color.fromRgb(0x16, 0x24, 0x3E);
    pub const border = Color.fromRgb(0x1E, 0x29, 0x3B);
    pub const border_active = Color.fromRgb(0x06, 0xB6, 0xD4);
    pub const text = Color.fromRgb(0xF8, 0xFA, 0xFC);
    pub const muted = Color.fromRgb(0x94, 0xA3, 0xB8);
    pub const dim = Color.fromRgb(0x64, 0x74, 0x8B);
    pub const npu_cyan = Color.fromRgb(0x06, 0xB6, 0xD4);
    pub const npu_cyan_hi = Color.fromRgb(0x22, 0xD3, 0xEE);
    pub const igpu_amber = Color.fromRgb(0xF5, 0x9E, 0x0B);
    pub const igpu_amber_hi = Color.fromRgb(0xFB, 0xBF, 0x24);
    pub const cpu_violet = Color.fromRgb(0x8B, 0x5C, 0xF6);
    pub const cpu_violet_hi = Color.fromRgb(0xA7, 0x8B, 0xFA);
    pub const ok = Color.fromRgb(0x10, 0xB9, 0x81);
    pub const err = Color.fromRgb(0xEF, 0x44, 0x44);
    pub const warn = Color.fromRgb(0xF5, 0x9E, 0x0B);
};

pub const Cell = struct {
    cp: u21 = ' ',
    fg: Color = .default,
    bg: Color = .default,
    bold: bool = false,
    dim: bool = false,

    pub fn eql(a: Cell, b: Cell) bool {
        return a.cp == b.cp and a.bold == b.bold and a.dim == b.dim and a.fg.eql(b.fg) and a.bg.eql(b.bg);
    }
};

// =============================================================================
// Capability & Size Detection
// =============================================================================

pub const TermSize = struct {
    cols: u16,
    rows: u16,
};

pub const TermConfig = struct {
    color_mode_arg: ColorModeArg = .auto,
    alt_screen: bool = true,
};

pub const TermCaps = struct {
    is_tty: bool,
    color_mode: ColorMode,
    size: TermSize,
    no_color: bool,
};

pub fn detectColorMode(arg: ColorModeArg, is_tty: bool, no_color: bool, colorterm: ?[]const u8, term: ?[]const u8, wt_session: bool) ColorMode {
    switch (arg) {
        .truecolor => return .truecolor,
        .c256 => return .c256,
        .mono => return .mono,
        .auto => {},
    }
    if (no_color) return .mono;
    if (colorterm) |ct| {
        if (std.ascii.eqlIgnoreCase(ct, "truecolor") or std.ascii.eqlIgnoreCase(ct, "24bit")) {
            return .truecolor;
        }
    }
    if (wt_session) return .truecolor;
    if (term) |t| {
        if (std.mem.indexOf(u8, t, "truecolor") != null or std.mem.indexOf(u8, t, "24bit") != null) return .truecolor;
        if (std.mem.indexOf(u8, t, "256color") != null) return .c256;
        if (std.ascii.eqlIgnoreCase(t, "dumb")) return .mono;
    }
    if (!is_tty) return .truecolor;
    if (comptime hrx.is_windows) return .truecolor;
    return .c256;
}

fn envSlice(name: [*:0]const u8, buf: []u8) ?[]const u8 {
    return hrx.getEnv(name, buf);
}

pub fn detectCapabilities(cfg: TermConfig, default_size: TermSize) TermCaps {
    var b_no_color: [64]u8 = undefined;
    var b_colorterm: [128]u8 = undefined;
    var b_term: [128]u8 = undefined;
    var b_wt: [64]u8 = undefined;

    const nc_raw = envSlice("NO_COLOR", &b_no_color);
    const no_color = (nc_raw != null and nc_raw.?.len > 0);
    const colorterm = envSlice("COLORTERM", &b_colorterm);
    const term = envSlice("TERM", &b_term);
    const wt_session = (envSlice("WT_SESSION", &b_wt) != null);

    const is_tty = queryIsTty();
    const size = querySizeWithFallback(default_size);
    const mode = detectColorMode(cfg.color_mode_arg, is_tty, no_color, colorterm, term, wt_session);

    return .{
        .is_tty = is_tty,
        .color_mode = mode,
        .size = size,
        .no_color = no_color,
    };
}

pub fn queryIsTty() bool {
    if (comptime hrx.is_windows) {
        const h_out = hrx.win.GetStdHandle(win_term.STD_OUTPUT_HANDLE) orelse return false;
        const h_in = hrx.win.GetStdHandle(win_term.STD_INPUT_HANDLE) orelse return false;
        var m_out: hrx.win.DWORD = 0;
        var m_in: hrx.win.DWORD = 0;
        return win_term.GetConsoleMode(h_out, &m_out) != 0 and win_term.GetConsoleMode(h_in, &m_in) != 0;
    } else if (comptime hrx.is_linux) {
        const c_tty = struct {
            extern "c" fn isatty(fd: c_int) c_int;
        };
        return c_tty.isatty(0) != 0 and c_tty.isatty(1) != 0;
    } else {
        return false;
    }
}

pub fn queryTerminalSize() ?TermSize {
    if (comptime hrx.is_windows) {
        const h_out = hrx.win.GetStdHandle(win_term.STD_OUTPUT_HANDLE) orelse return null;
        var csbi: win_term.CONSOLE_SCREEN_BUFFER_INFO = undefined;
        if (win_term.GetConsoleScreenBufferInfo(h_out, &csbi) == 0) return null;
        const cols_i = @as(i32, csbi.srWindow.Right) - @as(i32, csbi.srWindow.Left) + 1;
        const rows_i = @as(i32, csbi.srWindow.Bottom) - @as(i32, csbi.srWindow.Top) + 1;
        if (cols_i <= 0 or rows_i <= 0) return null;
        return .{
            .cols = @intCast(@min(cols_i, 1024)),
            .rows = @intCast(@min(rows_i, 512)),
        };
    } else if (comptime hrx.is_linux) {
        const Winsize = extern struct { row: u16, col: u16, xpixel: u16, ypixel: u16 };
        var ws: Winsize = .{ .row = 0, .col = 0, .xpixel = 0, .ypixel = 0 };
        if (std.os.linux.ioctl(1, std.os.linux.T.IOCGWINSZ, @intFromPtr(&ws)) == 0 and ws.col > 0 and ws.row > 0) {
            return .{ .cols = ws.col, .rows = ws.row };
        }
        return null;
    } else {
        return null;
    }
}

pub fn queryEnvSizeOrDefault(fallback: TermSize) TermSize {
    var cols = fallback.cols;
    var rows = fallback.rows;

    var cb: [32]u8 = undefined;
    if (envSlice("COLUMNS", &cb)) |cs| {
        if (std.fmt.parseInt(u16, std.mem.trim(u8, cs, " \t\r\n"), 10)) |v| {
            if (v > 0 and v <= 1024) cols = v;
        } else |_| {}
    }
    var lb: [32]u8 = undefined;
    if (envSlice("LINES", &lb)) |ls| {
        if (std.fmt.parseInt(u16, std.mem.trim(u8, ls, " \t\r\n"), 10)) |v| {
            if (v > 0 and v <= 512) rows = v;
        } else |_| {}
    }

    return .{ .cols = cols, .rows = rows };
}

pub fn querySizeWithFallback(fallback: TermSize) TermSize {
    var cols = fallback.cols;
    var rows = fallback.rows;

    if (queryTerminalSize()) |sz| {
        cols = sz.cols;
        rows = sz.rows;
    }

    return queryEnvSizeOrDefault(.{ .cols = cols, .rows = rows });
}

// =============================================================================
// Direct Chunked Stdout Writer (No 4096-byte Cap)
// =============================================================================

pub fn writeStdoutAll(bytes: []const u8) void {
    if (bytes.len == 0) return;
    if (comptime hrx.is_windows) {
        const h = hrx.win.GetStdHandle(win_term.STD_OUTPUT_HANDLE) orelse return;
        var off: usize = 0;
        while (off < bytes.len) {
            const chunk: hrx.win.DWORD = @intCast(@min(bytes.len - off, 32768));
            var written: hrx.win.DWORD = 0;
            if (hrx.win.WriteFile(h, bytes[off..].ptr, chunk, &written, null) == 0) return;
            if (written == 0) return;
            off += written;
        }
    } else if (comptime hrx.is_linux) {
        var off: usize = 0;
        while (off < bytes.len) {
            const rc = std.posix.system.write(1, bytes[off..].ptr, bytes.len - off);
            const err = std.posix.errno(rc);
            if (err == .INTR or err == .AGAIN) continue;
            if (err != .SUCCESS or rc <= 0) return;
            off += @intCast(rc);
        }
    }
}

pub fn writeStderrAll(bytes: []const u8) void {
    if (bytes.len == 0) return;
    if (comptime hrx.is_windows) {
        const h = hrx.win.GetStdHandle(hrx.win.STD_ERROR_HANDLE) orelse return;
        var off: usize = 0;
        while (off < bytes.len) {
            const chunk: hrx.win.DWORD = @intCast(@min(bytes.len - off, 32768));
            var written: hrx.win.DWORD = 0;
            if (hrx.win.WriteFile(h, bytes[off..].ptr, chunk, &written, null) == 0) return;
            if (written == 0) return;
            off += written;
        }
    } else if (comptime hrx.is_linux) {
        var off: usize = 0;
        while (off < bytes.len) {
            const rc = std.posix.system.write(2, bytes[off..].ptr, bytes.len - off);
            const err = std.posix.errno(rc);
            if (err == .INTR or err == .AGAIN) continue;
            if (err != .SUCCESS or rc <= 0) return;
            off += @intCast(rc);
        }
    }
}

// =============================================================================
// Shared Key Events & VT Escape Parser (Windows + Linux)
// =============================================================================

pub const Key = union(enum) {
    char: u21,
    enter,
    tab,
    backtab,
    backspace,
    esc,
    ctrl_c,
    ctrl_u,
    up,
    down,
    left,
    right,
    home,
    end,
    page_up,
    page_down,
    resize,
    eof,
};

pub const VtParser = struct {
    buf: [32]u8 = undefined,
    len: usize = 0,

    pub fn pushByte(self: *VtParser, b: u8) ?Key {
        if (self.len == 0) {
            if (b == 0x1B) {
                self.buf[0] = b;
                self.len = 1;
                return null;
            }
            return decodeSingleByte(b, self);
        }

        // Accumulating UTF-8 multibyte sequence
        if (self.buf[0] >= 0xC0) {
            if (self.len < self.buf.len) {
                self.buf[self.len] = b;
                self.len += 1;
            }
            const want = utf8ExpectedLen(self.buf[0]);
            if (self.len >= want) {
                const cp = std.unicode.utf8Decode(self.buf[0..want]) catch '?';
                self.len = 0;
                return .{ .char = cp };
            }
            return null;
        }

        // Accumulating ESC sequence
        if (self.len >= self.buf.len) {
            self.len = 0;
            return .esc;
        }
        self.buf[self.len] = b;
        self.len += 1;

        if (self.len == 2) {
            if (b == '[' or b == 'O') {
                return null; // CSI or SS3 prefix
            }
            // Unknown ESC + byte -> emit Esc and discard second byte
            self.len = 0;
            return .esc;
        }

        // SS3 sequence: ESC O <final>
        if (self.buf[1] == 'O' and self.len == 3) {
            self.len = 0;
            return switch (b) {
                'A' => .up,
                'B' => .down,
                'C' => .right,
                'D' => .left,
                'H' => .home,
                'F' => .end,
                else => null,
            };
        }

        // CSI sequence: ESC [ ... <final 0x40..0x7E>
        if (self.buf[1] == '[' and b >= 0x40 and b <= 0x7E) {
            const seq = self.buf[2..self.len];
            self.len = 0;
            return decodeCsi(seq);
        }

        return null;
    }

    pub fn flushPendingEsc(self: *VtParser) ?Key {
        if (self.len == 1 and self.buf[0] == 0x1B) {
            self.len = 0;
            return .esc;
        }
        if (self.len > 0) {
            self.len = 0;
        }
        return null;
    }
};

fn utf8ExpectedLen(lead: u8) usize {
    if ((lead & 0xE0) == 0xC0) return 2;
    if ((lead & 0xF0) == 0xE0) return 3;
    if ((lead & 0xF8) == 0xF0) return 4;
    return 1;
}

fn decodeSingleByte(b: u8, parser: *VtParser) ?Key {
    return switch (b) {
        0x03 => .ctrl_c,
        0x15 => .ctrl_u,
        '\r', '\n' => .enter,
        '\t' => .tab,
        0x08, 0x7F => .backspace,
        0x20...0x7E => .{ .char = b },
        else => blk: {
            if (b >= 0xC2 and b <= 0xF4) {
                parser.buf[0] = b;
                parser.len = 1;
            }
            break :blk null;
        },
    };
}

fn decodeCsi(seq: []const u8) ?Key {
    if (seq.len == 0) return null;
    const final = seq[seq.len - 1];
    const params = seq[0 .. seq.len - 1];
    return switch (final) {
        'A' => .up,
        'B' => .down,
        'C' => .right,
        'D' => .left,
        'H' => .home,
        'F' => .end,
        'Z' => .backtab,
        '~' => blk: {
            const first = if (std.mem.indexOfScalar(u8, params, ';')) |semi| params[0..semi] else params;
            const code = std.fmt.parseInt(u16, first, 10) catch break :blk null;
            break :blk switch (code) {
                1, 7 => .home,
                4, 8 => .end,
                5 => .page_up,
                6 => .page_down,
                else => null,
            };
        },
        else => null,
    };
}

// =============================================================================
// Color Mapping & ANSI Formatting
// =============================================================================

pub fn rgbTo256(c: Rgb) u8 {
    // Check grayscale ramp
    if (c.r == c.g and c.g == c.b) {
        if (c.r < 8) return 16;
        if (c.r > 248) return 231;
        const g_idx: u8 = @intCast(((@as(u16, c.r) - 8) * 24) / 247);
        return @as(u8, 232) + @min(g_idx, @as(u8, 23));
    }
    const r6: u8 = @intCast((@as(u16, c.r) * 5 + 127) / 255);
    const g6: u8 = @intCast((@as(u16, c.g) * 5 + 127) / 255);
    const b6: u8 = @intCast((@as(u16, c.b) * 5 + 127) / 255);
    return 16 + 36 * r6 + 6 * g6 + b6;
}

fn writeColorSgr(w: *std.Io.Writer, color: Color, is_bg: bool, mode: ColorMode) !void {
    if (mode == .mono) return;
    switch (color) {
        .default => try w.writeAll(if (is_bg) "\x1b[49m" else "\x1b[39m"),
        .idx => |i| {
            try w.print("\x1b[{d};5;{d}m", .{ if (is_bg) @as(u8, 48) else @as(u8, 38), i });
        },
        .rgb => |c| {
            switch (mode) {
                .truecolor => try w.print("\x1b[{d};2;{d};{d};{d}m", .{
                    if (is_bg) @as(u8, 48) else @as(u8, 38),
                    c.r,
                    c.g,
                    c.b,
                }),
                .c256 => try w.print("\x1b[{d};5;{d}m", .{
                    if (is_bg) @as(u8, 48) else @as(u8, 38),
                    rgbTo256(c),
                }),
                .mono => {},
            }
        },
    }
}

fn writeCellStyle(w: *std.Io.Writer, cell: Cell, cur_fg: *Color, cur_bg: *Color, cur_bold: *bool, cur_dim: *bool, mode: ColorMode) !void {
    if (cur_bold.* != cell.bold or cur_dim.* != cell.dim) {
        try w.writeAll("\x1b[0m");
        cur_fg.* = .default;
        cur_bg.* = .default;
        cur_bold.* = false;
        cur_dim.* = false;
        if (cell.bold) {
            try w.writeAll("\x1b[1m");
            cur_bold.* = true;
        }
        if (cell.dim) {
            try w.writeAll("\x1b[2m");
            cur_dim.* = true;
        }
    }
    if (!cur_fg.eql(cell.fg)) {
        try writeColorSgr(w, cell.fg, false, mode);
        cur_fg.* = cell.fg;
    }
    if (!cur_bg.eql(cell.bg)) {
        try writeColorSgr(w, cell.bg, true, mode);
        cur_bg.* = cell.bg;
    }
}

// =============================================================================
// Double-Buffered CellBuffer & Drawing Primitives
// =============================================================================

pub const CellBuffer = struct {
    allocator: std.mem.Allocator,
    width: u16,
    height: u16,
    back: []Cell,
    front: []Cell,
    has_front: bool = false,

    pub fn init(allocator: std.mem.Allocator, width: u16, height: u16) !CellBuffer {
        const w = @max(width, 1);
        const h = @max(height, 1);
        const total: usize = @as(usize, w) * @as(usize, h);
        const back = try allocator.alloc(Cell, total);
        errdefer allocator.free(back);
        const front = try allocator.alloc(Cell, total);
        @memset(back, Cell{});
        @memset(front, Cell{});
        return .{
            .allocator = allocator,
            .width = w,
            .height = h,
            .back = back,
            .front = front,
            .has_front = false,
        };
    }

    pub fn deinit(self: *CellBuffer) void {
        self.allocator.free(self.back);
        self.allocator.free(self.front);
        self.back = &.{};
        self.front = &.{};
    }

    pub fn resize(self: *CellBuffer, width: u16, height: u16) !void {
        const w = @max(width, 1);
        const h = @max(height, 1);
        if (w == self.width and h == self.height) return;
        const total: usize = @as(usize, w) * @as(usize, h);
        const new_back = try self.allocator.alloc(Cell, total);
        errdefer self.allocator.free(new_back);
        const new_front = try self.allocator.alloc(Cell, total);
        self.allocator.free(self.back);
        self.allocator.free(self.front);
        @memset(new_back, Cell{});
        @memset(new_front, Cell{});
        self.width = w;
        self.height = h;
        self.back = new_back;
        self.front = new_front;
        self.has_front = false;
    }

    pub fn clear(self: *CellBuffer, fg: Color, bg: Color) void {
        @memset(self.back, Cell{ .cp = ' ', .fg = fg, .bg = bg });
    }

    pub fn fillRect(self: *CellBuffer, x: u16, y: u16, w: u16, h: u16, cp: u21, fg: Color, bg: Color) void {
        const x_end = @min(@as(usize, x) + w, self.width);
        const y_end = @min(@as(usize, y) + h, self.height);
        var ry: usize = y;
        while (ry < y_end) : (ry += 1) {
            var rx: usize = x;
            while (rx < x_end) : (rx += 1) {
                self.back[ry * self.width + rx] = .{ .cp = cp, .fg = fg, .bg = bg };
            }
        }
    }

    pub fn setCell(self: *CellBuffer, x: usize, y: usize, cell: Cell) void {
        if (x >= self.width or y >= self.height) return;
        self.back[y * self.width + x] = cell;
    }

    pub fn getBackCell(self: *const CellBuffer, x: usize, y: usize) Cell {
        if (x >= self.width or y >= self.height) return .{};
        return self.back[y * self.width + x];
    }

    pub fn drawText(self: *CellBuffer, x: usize, y: usize, max_w: usize, text: []const u8, fg: Color, bg: Color, bold: bool, dim: bool) void {
        if (y >= self.height or x >= self.width or max_w == 0) return;
        const limit = @min(self.width, x + max_w);
        var col = x;
        var it = std.unicode.Utf8View.initUnchecked(text).iterator();
        while (it.nextCodepoint()) |cp| {
            if (col >= limit) break;
            if (cp == '\n' or cp == '\r') break;
            const out_cp: u21 = if (cp == '\t') ' ' else if (cp < 0x20 or cp == 0x7F) '?' else cp;
            self.back[y * self.width + col] = .{
                .cp = out_cp,
                .fg = fg,
                .bg = bg,
                .bold = bold,
                .dim = dim,
            };
            col += 1;
        }
    }

    pub fn drawTextTruncated(self: *CellBuffer, x: usize, y: usize, max_w: usize, text: []const u8, fg: Color, bg: Color, bold: bool, dim: bool) void {
        if (y >= self.height or x >= self.width or max_w == 0) return;
        const avail = @min(max_w, self.width - x);
        if (avail == 0) return;

        // Count UTF-8 codepoints
        var cp_count: usize = 0;
        var it0 = std.unicode.Utf8View.initUnchecked(text).iterator();
        while (it0.nextCodepoint()) |cp| {
            if (cp == '\n' or cp == '\r') break;
            cp_count += 1;
        }

        if (cp_count <= avail) {
            self.drawText(x, y, avail, text, fg, bg, bold, dim);
            return;
        }

        if (avail == 1) {
            self.setCell(x, y, .{ .cp = 0x2026, .fg = fg, .bg = bg, .bold = bold, .dim = dim });
            return;
        }

        var col = x;
        var it = std.unicode.Utf8View.initUnchecked(text).iterator();
        while (it.nextCodepoint()) |cp| {
            if (col >= x + avail - 1) break;
            if (cp == '\n' or cp == '\r') break;
            const out_cp: u21 = if (cp == '\t') ' ' else if (cp < 0x20 or cp == 0x7F) '?' else cp;
            self.back[y * self.width + col] = .{
                .cp = out_cp,
                .fg = fg,
                .bg = bg,
                .bold = bold,
                .dim = dim,
            };
            col += 1;
        }
        self.setCell(x + avail - 1, y, .{ .cp = 0x2026, .fg = fg, .bg = bg, .bold = bold, .dim = dim });
    }

    pub fn drawHLine(self: *CellBuffer, x: usize, y: usize, w: usize, fg: Color, bg: Color) void {
        if (y >= self.height or x >= self.width) return;
        const end = @min(self.width, x + w);
        var c = x;
        while (c < end) : (c += 1) {
            self.setCell(c, y, .{ .cp = 0x2500, .fg = fg, .bg = bg });
        }
    }

    pub fn drawBox(self: *CellBuffer, x: usize, y: usize, w: usize, h: usize, title: ?[]const u8, border_fg: Color, title_fg: Color, bg: Color) void {
        if (w < 2 or h < 2 or x >= self.width or y >= self.height) return;
        const x1 = @min(self.width - 1, x + w - 1);
        const y1 = @min(self.height - 1, y + h - 1);
        if (x1 <= x or y1 <= y) return;

        self.fillRect(@intCast(x), @intCast(y), @intCast(x1 - x + 1), @intCast(y1 - y + 1), ' ', title_fg, bg);

        self.setCell(x, y, .{ .cp = 0x250C, .fg = border_fg, .bg = bg });
        self.setCell(x1, y, .{ .cp = 0x2510, .fg = border_fg, .bg = bg });
        self.setCell(x, y1, .{ .cp = 0x2514, .fg = border_fg, .bg = bg });
        self.setCell(x1, y1, .{ .cp = 0x2518, .fg = border_fg, .bg = bg });

        var cx = x + 1;
        while (cx < x1) : (cx += 1) {
            self.setCell(cx, y, .{ .cp = 0x2500, .fg = border_fg, .bg = bg });
            self.setCell(cx, y1, .{ .cp = 0x2500, .fg = border_fg, .bg = bg });
        }
        var cy = y + 1;
        while (cy < y1) : (cy += 1) {
            self.setCell(x, cy, .{ .cp = 0x2502, .fg = border_fg, .bg = bg });
            self.setCell(x1, cy, .{ .cp = 0x2502, .fg = border_fg, .bg = bg });
        }

        if (title) |t| {
            if (t.len > 0 and x1 - x > 4) {
                const max_t = (x1 - x) - 3;
                self.setCell(x + 2, y, .{ .cp = ' ', .fg = title_fg, .bg = bg });
                self.drawTextTruncated(x + 3, y, max_t - 1, t, title_fg, bg, true, false);
            }
        }
    }

    /// Writes a synchronized diff (`\x1b[?2026h...\x1b[?2026l`) against `front` into `writer`,
    /// then swaps/copies `back` into `front`.
    pub fn writeDiff(self: *CellBuffer, w: *std.Io.Writer, mode: ColorMode, force_full: bool) !void {
        const full = force_full or !self.has_front;

        var any_change = full;
        if (!full) {
            for (self.back, self.front) |b, f| {
                if (!b.eql(f)) {
                    any_change = true;
                    break;
                }
            }
        }
        if (!any_change) return;

        try w.writeAll("\x1b[?2026h");
        if (full) {
            try w.writeAll("\x1b[0m\x1b[H");
        }

        var cur_fg: Color = .default;
        var cur_bg: Color = .default;
        var cur_bold = false;
        var cur_dim = false;

        var y: usize = 0;
        while (y < self.height) : (y += 1) {
            var x: usize = 0;
            var cursor_x: ?usize = if (full and y == 0) 0 else null;
            while (x < self.width) : (x += 1) {
                const idx = y * self.width + x;
                const cell = self.back[idx];
                if (!full and cell.eql(self.front[idx])) {
                    cursor_x = null;
                    continue;
                }
                if (cursor_x == null or cursor_x.? != x) {
                    try w.print("\x1b[{d};{d}H", .{ y + 1, x + 1 });
                }
                try writeCellStyle(w, cell, &cur_fg, &cur_bg, &cur_bold, &cur_dim, mode);
                var utf8_buf: [4]u8 = undefined;
                const ulen = std.unicode.utf8Encode(cell.cp, &utf8_buf) catch blk: {
                    utf8_buf[0] = '?';
                    break :blk 1;
                };
                try w.writeAll(utf8_buf[0..ulen]);
                cursor_x = x + 1;
            }
        }

        try w.writeAll("\x1b[0m\x1b[?2026l");
        @memcpy(self.front, self.back);
        self.has_front = true;
    }

    pub fn renderToAnsiBuffer(self: *CellBuffer, allocator: std.mem.Allocator, mode: ColorMode) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        try self.writeDiff(&aw.writer, mode, true);
        return aw.toOwnedSlice();
    }

    pub fn renderToPlainBuffer(self: *const CellBuffer, allocator: std.mem.Allocator) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        var y: usize = 0;
        while (y < self.height) : (y += 1) {
            if (y > 0) try aw.writer.writeByte('\n');
            var x: usize = 0;
            while (x < self.width) : (x += 1) {
                const cp = self.back[y * self.width + x].cp;
                var utf8_buf: [4]u8 = undefined;
                const ulen = std.unicode.utf8Encode(cp, &utf8_buf) catch blk: {
                    utf8_buf[0] = '?';
                    break :blk 1;
                };
                try aw.writer.writeAll(utf8_buf[0..ulen]);
            }
        }
        return aw.toOwnedSlice();
    }
};

// =============================================================================
// Half-Block TrueColor TriHelix Emblem (24x5 cells = 24x10 pixels)
// =============================================================================

pub const EMBLEM_COLS: usize = 24;
pub const EMBLEM_ROWS: usize = 5;
pub const EMBLEM_PIX_ROWS: usize = 10;

const helix_pixels: [EMBLEM_PIX_ROWS][EMBLEM_COLS]Rgb = blk: {
    @setEvalBranchQuota(100_000);
    const bg = Rgb{ .r = 0x0B, .g = 0x10, .b = 0x20 };
    const rung = Rgb{ .r = 0x25, .g = 0x33, .b = 0x4D };
    const cyan = Rgb{ .r = 0x06, .g = 0xB6, .b = 0xD4 };
    const cyan_hi = Rgb{ .r = 0x22, .g = 0xD3, .b = 0xEE };
    const amber = Rgb{ .r = 0xF5, .g = 0x9E, .b = 0x0B };
    const amber_hi = Rgb{ .r = 0xFB, .g = 0xBF, .b = 0x24 };
    const violet = Rgb{ .r = 0x8B, .g = 0x5C, .b = 0xF6 };
    const violet_hi = Rgb{ .r = 0xA7, .g = 0x8B, .b = 0xFA };
    const node_white = Rgb{ .r = 0xF8, .g = 0xFA, .b = 0xFC };

    var px: [EMBLEM_PIX_ROWS][EMBLEM_COLS]Rgb = @splat(@splat(bg));

    const pi: f64 = std.math.pi;
    var x: usize = 0;
    while (x < EMBLEM_COLS) : (x += 1) {
        const theta: f64 = (2.0 * pi * @as(f64, @floatFromInt(x))) / @as(f64, @floatFromInt(EMBLEM_COLS));
        const y1_f = 4.5 + 3.6 * @sin(theta);
        const y2_f = 4.5 + 3.6 * @sin(theta + (2.0 * pi / 3.0));
        const y3_f = 4.5 + 3.6 * @sin(theta + (4.0 * pi / 3.0));

        const y1: usize = @intFromFloat(@round(y1_f));
        const y2: usize = @intFromFloat(@round(y2_f));
        const y3: usize = @intFromFloat(@round(y3_f));

        // Base-pair rungs at regular intervals
        if (x == 3 or x == 9 or x == 15 or x == 21) {
            const ymin = @min(y1, @min(y2, y3));
            const ymax = @max(y1, @max(y2, y3));
            var ry: usize = ymin;
            while (ry <= ymax and ry < EMBLEM_PIX_ROWS) : (ry += 1) {
                px[ry][x] = rung;
            }
        }

        // Paint strands back-to-front: Violet -> Amber -> Cyan
        if (y3 < EMBLEM_PIX_ROWS) px[y3][x] = if (x % 6 == 4) violet_hi else violet;
        if (y2 < EMBLEM_PIX_ROWS) px[y2][x] = if (x % 6 == 2) amber_hi else amber;
        if (y1 < EMBLEM_PIX_ROWS) px[y1][x] = if (x % 6 == 0) cyan_hi else cyan;

        // Bright crossing highlights
        if (x == 11 or x == 12) {
            px[4][x] = node_white;
        }
    }
    break :blk px;
};

pub fn drawTriHelixEmblem(buf: *CellBuffer, x: usize, y: usize, avail_w: usize, color_mode: ColorMode) usize {
    if (color_mode == .truecolor and avail_w >= EMBLEM_COLS and y + EMBLEM_ROWS <= buf.height) {
        var r: usize = 0;
        while (r < EMBLEM_ROWS) : (r += 1) {
            const top_row = helix_pixels[r * 2];
            const bot_row = helix_pixels[r * 2 + 1];
            var c: usize = 0;
            while (c < EMBLEM_COLS) : (c += 1) {
                buf.setCell(x + c, y + r, .{
                    .cp = 0x2580, // '▀' Upper Half Block
                    .fg = .{ .rgb = top_row[c] },
                    .bg = .{ .rgb = bot_row[c] },
                });
            }
        }
        return EMBLEM_ROWS;
    }

    // Graceful degradation for 256 / mono / NO_COLOR / narrow sidebar (<24 cols)
    if (avail_w >= 24) {
        buf.drawTextTruncated(x, y, avail_w, "TriHelix", Palette.text, Palette.bg_void, true, false);
        if (y + 1 < buf.height) {
            buf.drawTextTruncated(x, y + 1, avail_w, "XDNA2 \u{00b7} iGPU \u{00b7} CPU", Palette.npu_cyan_hi, Palette.bg_void, false, false);
            return 2;
        }
        return 1;
    }

    buf.drawTextTruncated(x, y, avail_w, "TriHelix // XDNA2", Palette.text, Palette.bg_void, true, false);
    return 1;
}

// =============================================================================
// Cross-Platform Interactive Terminal Lifecycle
// =============================================================================

var g_sig_stop: std.atomic.Value(bool) = .init(false);
var g_sig_winch: std.atomic.Value(bool) = .init(false);

fn linuxSignalHandler(sig: std.posix.SIG) callconv(.c) void {
    switch (sig) {
        .WINCH => g_sig_winch.store(true, .release),
        else => g_sig_stop.store(true, .release),
    }
}

fn winCtrlHandler(ctrl_type: hrx.win.DWORD) callconv(.winapi) hrx.win.BOOL {
    switch (ctrl_type) {
        win_term.CTRL_C_EVENT, win_term.CTRL_BREAK_EVENT, win_term.CTRL_CLOSE_EVENT => {
            g_sig_stop.store(true, .release);
            return 1;
        },
        else => return 0,
    }
}

pub fn signalStopRequested() bool {
    return g_sig_stop.load(.acquire);
}

pub fn clearSignalFlags() void {
    g_sig_stop.store(false, .release);
    g_sig_winch.store(false, .release);
}

pub const Terminal = struct {
    io: std.Io,
    caps: TermCaps,
    alt_screen: bool,
    raw_active: bool = false,
    mu: std.Io.Mutex = .init,
    parser: VtParser = .{},
    pending_buf: [64]u8 = undefined,
    pending_len: usize = 0,
    pending_pos: usize = 0,
    eof_reached: bool = false,
    last_size: TermSize,

    // Saved Linux termios
    saved_termios: if (hrx.is_linux) ?std.posix.termios else void = if (hrx.is_linux) null else {},

    // Saved Windows console modes & codepage
    saved_win_in_mode: if (hrx.is_windows) ?hrx.win.DWORD else void = if (hrx.is_windows) null else {},
    saved_win_out_mode: if (hrx.is_windows) ?hrx.win.DWORD else void = if (hrx.is_windows) null else {},
    saved_win_cp: if (hrx.is_windows) ?u32 else void = if (hrx.is_windows) null else {},
    win_ctrl_installed: bool = false,

    pub fn open(io: std.Io, cfg: TermConfig) !Terminal {
        clearSignalFlags();
        const caps = detectCapabilities(cfg, .{ .cols = 128, .rows = 36 });
        if (!caps.is_tty) return error.NotATerminal;
        var term = Terminal{
            .io = io,
            .caps = caps,
            .alt_screen = cfg.alt_screen and caps.is_tty,
            .last_size = caps.size,
        };
        try term.enterRawMode();
        return term;
    }

    pub fn pushPendingBytes(self: *Terminal, bytes: []const u8) void {
        if (bytes.len == 0) return;
        if (self.pending_pos > 0) {
            const rem = self.pending_len - self.pending_pos;
            if (rem > 0) {
                std.mem.copyForwards(u8, self.pending_buf[0..rem], self.pending_buf[self.pending_pos..self.pending_len]);
            }
            self.pending_len = rem;
            self.pending_pos = 0;
        }
        const avail = self.pending_buf.len - self.pending_len;
        const n = @min(bytes.len, avail);
        @memcpy(self.pending_buf[self.pending_len .. self.pending_len + n], bytes[0..n]);
        self.pending_len += n;
    }

    pub fn drainPendingKeys(self: *Terminal) ?Key {
        while (self.pending_pos < self.pending_len) {
            const b = self.pending_buf[self.pending_pos];
            self.pending_pos += 1;
            if (self.pending_pos >= self.pending_len) {
                self.pending_pos = 0;
                self.pending_len = 0;
            }
            if (self.parser.pushByte(b)) |k| return k;
        }
        return null;
    }

    pub fn enterRawMode(self: *Terminal) !void {
        if (self.raw_active) return;
        if (comptime hrx.is_windows) {
            const h_in = hrx.win.GetStdHandle(win_term.STD_INPUT_HANDLE) orelse return error.ConsoleUnavailable;
            const h_out = hrx.win.GetStdHandle(win_term.STD_OUTPUT_HANDLE) orelse return error.ConsoleUnavailable;

            var orig_in: hrx.win.DWORD = 0;
            var orig_out: hrx.win.DWORD = 0;
            if (win_term.GetConsoleMode(h_in, &orig_in) == 0) return error.ConsoleUnavailable;
            if (win_term.GetConsoleMode(h_out, &orig_out) == 0) return error.ConsoleUnavailable;

            self.saved_win_in_mode = orig_in;
            self.saved_win_out_mode = orig_out;
            self.saved_win_cp = win_term.GetConsoleOutputCP();

            _ = win_term.SetConsoleOutputCP(win_term.CP_UTF8);

            const new_out = orig_out | win_term.ENABLE_VIRTUAL_TERMINAL_PROCESSING | win_term.ENABLE_PROCESSED_OUTPUT;
            if (win_term.SetConsoleMode(h_out, new_out) == 0) {
                self.restorePlatform();
                return error.ConsoleModeFailed;
            }

            // Use VT input on stdin (never mix ReadConsoleInputW).
            var new_in = orig_in | win_term.ENABLE_VIRTUAL_TERMINAL_INPUT;
            new_in &= ~(win_term.ENABLE_LINE_INPUT |
                win_term.ENABLE_ECHO_INPUT |
                win_term.ENABLE_PROCESSED_INPUT |
                win_term.ENABLE_WINDOW_INPUT |
                win_term.ENABLE_MOUSE_INPUT |
                win_term.ENABLE_QUICK_EDIT_MODE);
            if (win_term.SetConsoleMode(h_in, new_in) == 0) {
                self.restorePlatform();
                return error.ConsoleModeFailed;
            }

            _ = win_term.SetConsoleCtrlHandler(winCtrlHandler, 1);
            self.win_ctrl_installed = true;
            self.raw_active = true;
        } else if (comptime hrx.is_linux) {
            const orig = try std.posix.tcgetattr(0);
            self.saved_termios = orig;
            var raw = orig;
            raw.lflag.ICANON = false;
            raw.lflag.ECHO = false;
            raw.lflag.ISIG = false;
            raw.lflag.IEXTEN = false;
            raw.iflag.IXON = false;
            raw.iflag.ICRNL = false;
            raw.cc[@intFromEnum(std.posix.V.MIN)] = 0;
            raw.cc[@intFromEnum(std.posix.V.TIME)] = 1; // 100 ms read timeout
            try std.posix.tcsetattr(0, .NOW, raw);

            const sa = std.posix.Sigaction{
                .handler = .{ .handler = linuxSignalHandler },
                .mask = std.posix.sigemptyset(),
                .flags = 0,
            };
            std.posix.sigaction(.INT, &sa, null);
            std.posix.sigaction(.TERM, &sa, null);
            std.posix.sigaction(.WINCH, &sa, null);
            self.raw_active = true;
        }

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.alt_screen) {
            writeStdoutAll("\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H");
        } else {
            writeStdoutAll("\x1b[?25l\x1b[2J\x1b[H");
        }
    }

    fn restorePlatform(self: *Terminal) void {
        if (comptime hrx.is_windows) {
            if (self.win_ctrl_installed) {
                _ = win_term.SetConsoleCtrlHandler(winCtrlHandler, 0);
                self.win_ctrl_installed = false;
            }
            if (self.saved_win_in_mode) |m| {
                if (hrx.win.GetStdHandle(win_term.STD_INPUT_HANDLE)) |h_in| {
                    _ = win_term.SetConsoleMode(h_in, m);
                }
                self.saved_win_in_mode = null;
            }
            if (self.saved_win_out_mode) |m| {
                if (hrx.win.GetStdHandle(win_term.STD_OUTPUT_HANDLE)) |h_out| {
                    _ = win_term.SetConsoleMode(h_out, m);
                }
                self.saved_win_out_mode = null;
            }
            if (self.saved_win_cp) |cp| {
                _ = win_term.SetConsoleOutputCP(cp);
                self.saved_win_cp = null;
            }
        } else if (comptime hrx.is_linux) {
            if (self.saved_termios) |orig| {
                std.posix.tcsetattr(0, .NOW, orig) catch {};
                self.saved_termios = null;
            }
            const dfl = std.posix.Sigaction{
                .handler = .{ .handler = std.posix.SIG.DFL },
                .mask = std.posix.sigemptyset(),
                .flags = 0,
            };
            std.posix.sigaction(.INT, &dfl, null);
            std.posix.sigaction(.TERM, &dfl, null);
            std.posix.sigaction(.WINCH, &dfl, null);
        }
    }

    pub fn close(self: *Terminal) void {
        if (self.raw_active) {
            self.mu.lockUncancelable(self.io);
            if (self.alt_screen) {
                writeStdoutAll("\x1b[?2026l\x1b[0m\x1b[?25h\x1b[?1049l");
            } else {
                writeStdoutAll("\x1b[?2026l\x1b[0m\x1b[?25h\r\n");
            }
            self.mu.unlock(self.io);
            self.restorePlatform();
            self.raw_active = false;
        }
    }

    pub fn currentSize(self: *Terminal) TermSize {
        const sz = querySizeWithFallback(self.last_size);
        self.last_size = sz;
        return sz;
    }

    pub fn flushDiff(self: *Terminal, allocator: std.mem.Allocator, buf: *CellBuffer, force_full: bool) !void {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        try buf.writeDiff(&aw.writer, self.caps.color_mode, force_full);
        const bytes = aw.written();
        if (bytes.len == 0) return;

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        writeStdoutAll(bytes);
    }

    /// Reads the next input key or resize notification, waiting up to `timeout_ms`.
    pub fn readKey(self: *Terminal, timeout_ms: u32) ?Key {
        if (signalStopRequested()) return .ctrl_c;
        if (self.drainPendingKeys()) |k| return k;
        if (self.eof_reached) {
            if (self.parser.flushPendingEsc()) |k| return k;
            return .eof;
        }

        const effective_timeout: u32 = if (self.parser.len == 1 and self.parser.buf[0] == 0x1B)
            @min(timeout_ms, 10)
        else
            timeout_ms;

        if (comptime hrx.is_linux) {
            if (g_sig_winch.swap(false, .acq_rel)) {
                return .resize;
            }
            var fds = [_]std.posix.pollfd{.{
                .fd = 0,
                .events = std.posix.POLL.IN,
                .revents = 0,
            }};
            const ready = std.posix.poll(&fds, @intCast(effective_timeout)) catch 0;
            if (signalStopRequested()) return .ctrl_c;
            if (g_sig_winch.swap(false, .acq_rel)) return .resize;
            if (ready <= 0) {
                return self.parser.flushPendingEsc();
            }
            if ((fds[0].revents & std.posix.POLL.IN) == 0) {
                if ((fds[0].revents & (std.posix.POLL.HUP | std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0) {
                    self.eof_reached = true;
                    if (self.parser.flushPendingEsc()) |k| return k;
                    return .eof;
                }
                return self.parser.flushPendingEsc();
            }

            var byte_buf: [64]u8 = undefined;
            const n_rc = std.posix.system.read(0, &byte_buf, byte_buf.len);
            const r_err = std.posix.errno(n_rc);
            if (r_err == .INTR or r_err == .AGAIN) {
                if (signalStopRequested()) return .ctrl_c;
                if (g_sig_winch.swap(false, .acq_rel)) return .resize;
                return self.parser.flushPendingEsc();
            }
            if (r_err != .SUCCESS or n_rc <= 0) {
                self.eof_reached = true;
                if (self.parser.flushPendingEsc()) |k| return k;
                return .eof;
            }
            const n: usize = @intCast(n_rc);
            self.pushPendingBytes(byte_buf[0..n]);
            if (self.drainPendingKeys()) |k| return k;

            // Give multi-byte escape sequence a tiny 10ms grace if lone ESC arrived
            if (self.parser.len == 1 and self.parser.buf[0] == 0x1B) {
                var fds2 = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
                const r2 = std.posix.poll(&fds2, 10) catch 0;
                if (r2 > 0 and (fds2[0].revents & std.posix.POLL.IN) != 0) {
                    const n2_rc = std.posix.system.read(0, &byte_buf, byte_buf.len);
                    const r2_err = std.posix.errno(n2_rc);
                    if (r2_err == .SUCCESS and n2_rc > 0) {
                        const n2: usize = @intCast(n2_rc);
                        self.pushPendingBytes(byte_buf[0..n2]);
                        if (self.drainPendingKeys()) |k| return k;
                    } else if (r2_err != .INTR and r2_err != .AGAIN) {
                        self.eof_reached = true;
                    }
                }
                return self.parser.flushPendingEsc();
            }
            return null;
        } else if (comptime hrx.is_windows) {
            const new_sz = querySizeWithFallback(self.last_size);
            if (new_sz.cols != self.last_size.cols or new_sz.rows != self.last_size.rows) {
                self.last_size = new_sz;
                return .resize;
            }
            const h_in = hrx.win.GetStdHandle(win_term.STD_INPUT_HANDLE) orelse {
                self.eof_reached = true;
                return .eof;
            };
            const wr = hrx.win.WaitForSingleObject(h_in, effective_timeout);
            if (signalStopRequested()) return .ctrl_c;
            if (wr == win_term.WAIT_FAILED) {
                self.eof_reached = true;
                if (self.parser.flushPendingEsc()) |k| return k;
                return .eof;
            }
            if (wr != win_term.WAIT_OBJECT_0) {
                return self.parser.flushPendingEsc();
            }

            var byte_buf: [64]u8 = undefined;
            var got: hrx.win.DWORD = 0;
            if (hrx.win.ReadFile(h_in, &byte_buf, byte_buf.len, &got, null) == 0 or got == 0) {
                self.eof_reached = true;
                if (self.parser.flushPendingEsc()) |k| return k;
                return .eof;
            }
            self.pushPendingBytes(byte_buf[0..got]);
            if (self.drainPendingKeys()) |k| return k;

            if (self.parser.len == 1 and self.parser.buf[0] == 0x1B) {
                if (hrx.win.WaitForSingleObject(h_in, 10) == win_term.WAIT_OBJECT_0) {
                    var got2: hrx.win.DWORD = 0;
                    if (hrx.win.ReadFile(h_in, &byte_buf, byte_buf.len, &got2, null) != 0 and got2 > 0) {
                        self.pushPendingBytes(byte_buf[0..got2]);
                        if (self.drainPendingKeys()) |k| return k;
                    } else {
                        self.eof_reached = true;
                    }
                }
                return self.parser.flushPendingEsc();
            }
            return null;
        } else {
            return null;
        }
    }
};

// =============================================================================
// Unit Tests
// =============================================================================

test "detectColorMode honors NO_COLOR, COLORTERM, and explicit overrides" {
    try std.testing.expectEqual(ColorMode.mono, detectColorMode(.auto, true, true, "truecolor", "xterm-256color", true));
    try std.testing.expectEqual(ColorMode.truecolor, detectColorMode(.truecolor, true, true, null, null, false));
    try std.testing.expectEqual(ColorMode.truecolor, detectColorMode(.auto, true, false, "truecolor", "xterm", false));
    try std.testing.expectEqual(ColorMode.truecolor, detectColorMode(.auto, true, false, "24bit", "xterm", false));
    try std.testing.expectEqual(ColorMode.c256, detectColorMode(.auto, true, false, null, "xterm-256color", false));
    try std.testing.expectEqual(ColorMode.c256, detectColorMode(.c256, true, false, "truecolor", null, true));
    try std.testing.expectEqual(ColorMode.mono, detectColorMode(.mono, true, false, "truecolor", null, true));
}

test "VtParser decodes arrows, Shift+Tab, PgUp/PgDn, Home/End, Ctrl+C, Esc, and UTF-8" {
    var p = VtParser{};

    // Up arrow: ESC [ A
    try std.testing.expect(p.pushByte(0x1B) == null);
    try std.testing.expect(p.pushByte('[') == null);
    try std.testing.expectEqual(Key.up, p.pushByte('A').?);

    // Down, Right, Left
    for ([_]struct { b: u8, k: Key }{
        .{ .b = 'B', .k = .down },
        .{ .b = 'C', .k = .right },
        .{ .b = 'D', .k = .left },
    }) |tc| {
        _ = p.pushByte(0x1B);
        _ = p.pushByte('[');
        try std.testing.expectEqual(tc.k, p.pushByte(tc.b).?);
    }

    // Shift+Tab: ESC [ Z
    _ = p.pushByte(0x1B);
    _ = p.pushByte('[');
    try std.testing.expectEqual(Key.backtab, p.pushByte('Z').?);

    // PgUp: ESC [ 5 ~
    _ = p.pushByte(0x1B);
    _ = p.pushByte('[');
    _ = p.pushByte('5');
    try std.testing.expectEqual(Key.page_up, p.pushByte('~').?);

    // PgDn: ESC [ 6 ~
    _ = p.pushByte(0x1B);
    _ = p.pushByte('[');
    _ = p.pushByte('6');
    try std.testing.expectEqual(Key.page_down, p.pushByte('~').?);

    // Home/End via SS3
    _ = p.pushByte(0x1B);
    _ = p.pushByte('O');
    try std.testing.expectEqual(Key.home, p.pushByte('H').?);
    _ = p.pushByte(0x1B);
    _ = p.pushByte('O');
    try std.testing.expectEqual(Key.end, p.pushByte('F').?);

    // Control keys
    try std.testing.expectEqual(Key.ctrl_c, p.pushByte(0x03).?);
    try std.testing.expectEqual(Key.ctrl_u, p.pushByte(0x15).?);
    try std.testing.expectEqual(Key.enter, p.pushByte('\r').?);
    try std.testing.expectEqual(Key.tab, p.pushByte('\t').?);
    try std.testing.expectEqual(Key.backspace, p.pushByte(0x7F).?);

    // Standalone Esc flush
    try std.testing.expect(p.pushByte(0x1B) == null);
    try std.testing.expectEqual(Key.esc, p.flushPendingEsc().?);

    // UTF-8 '·' (0xC2 0xB7)
    try std.testing.expect(p.pushByte(0xC2) == null);
    const k_dot = p.pushByte(0xB7).?;
    try std.testing.expectEqual(Key{ .char = 0x00B7 }, k_dot);
}

test "CellBuffer diffing emits synchronized update brackets and minimal diffs" {
    const a = std.testing.allocator;
    var cb = try CellBuffer.init(a, 12, 3);
    defer cb.deinit();

    cb.clear(Palette.text, Palette.bg_void);
    cb.drawText(1, 1, 10, "TriHelix", Palette.npu_cyan_hi, Palette.bg_void, true, false);

    // First render (full)
    const ansi1 = try cb.renderToAnsiBuffer(a, .truecolor);
    defer a.free(ansi1);
    try std.testing.expect(std.mem.startsWith(u8, ansi1, "\x1b[?2026h"));
    try std.testing.expect(std.mem.endsWith(u8, ansi1, "\x1b[?2026l"));
    try std.testing.expect(std.mem.indexOf(u8, ansi1, "TriHelix") != null);
    try std.testing.expect(std.mem.indexOf(u8, ansi1, "\x1b[38;2;34;211;238m") != null);

    // Identical frame diff should emit 0 bytes
    var aw_empty: std.Io.Writer.Allocating = .init(a);
    defer aw_empty.deinit();
    try cb.writeDiff(&aw_empty.writer, .truecolor, false);
    try std.testing.expectEqual(@as(usize, 0), aw_empty.written().len);

    // Single cell change should emit small diff, not full grid
    cb.setCell(10, 1, .{ .cp = '!', .fg = Palette.ok, .bg = Palette.bg_void, .bold = true });
    var aw_diff: std.Io.Writer.Allocating = .init(a);
    defer aw_diff.deinit();
    try cb.writeDiff(&aw_diff.writer, .truecolor, false);
    const diff_bytes = aw_diff.written();
    try std.testing.expect(diff_bytes.len > 0);
    try std.testing.expect(diff_bytes.len < ansi1.len);
    try std.testing.expect(std.mem.indexOf(u8, diff_bytes, "\x1b[2;11H") != null);
    try std.testing.expect(std.mem.indexOf(u8, diff_bytes, "!") != null);
}

test "TrueColor half-block TriHelix emblem vs narrow and NO_COLOR fallback" {
    const a = std.testing.allocator;

    // 1. TrueColor + width >= 24 renders 24x5 half-block '▀' emblem with brand RGBs
    var cb_tc = try CellBuffer.init(a, 28, 7);
    defer cb_tc.deinit();
    cb_tc.clear(Palette.text, Palette.bg_void);
    const rows_used = drawTriHelixEmblem(&cb_tc, 1, 1, 26, .truecolor);
    try std.testing.expectEqual(@as(usize, 5), rows_used);
    try std.testing.expectEqual(@as(u21, 0x2580), cb_tc.getBackCell(1, 1).cp);

    const ansi_tc = try cb_tc.renderToAnsiBuffer(a, .truecolor);
    defer a.free(ansi_tc);
    try std.testing.expect(std.mem.indexOf(u8, ansi_tc, "\u{2580}") != null);
    // Cyan #06B6D4 (6;182;212), Amber #F59E0B (245;158;11), Violet #8B5CF6 (139;92;246), Void #0B1020 (11;16;32)
    try std.testing.expect(std.mem.indexOf(u8, ansi_tc, "6;182;212") != null);
    try std.testing.expect(std.mem.indexOf(u8, ansi_tc, "245;158;11") != null);
    try std.testing.expect(std.mem.indexOf(u8, ansi_tc, "139;92;246") != null);
    try std.testing.expect(std.mem.indexOf(u8, ansi_tc, "11;16;32") != null);

    // 2. Mono / NO_COLOR falls back to crisp wordmark without half-blocks
    var cb_mono = try CellBuffer.init(a, 28, 5);
    defer cb_mono.deinit();
    cb_mono.clear(Palette.text, Palette.bg_void);
    const rows_mono = drawTriHelixEmblem(&cb_mono, 1, 0, 26, .mono);
    try std.testing.expectEqual(@as(usize, 2), rows_mono);
    const plain_mono = try cb_mono.renderToPlainBuffer(a);
    defer a.free(plain_mono);
    try std.testing.expect(std.mem.indexOf(u8, plain_mono, "TriHelix") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain_mono, "\u{2580}") == null);

    // 3. Narrow (<24 cols) even under TrueColor falls back to wordmark
    var cb_narrow = try CellBuffer.init(a, 20, 5);
    defer cb_narrow.deinit();
    cb_narrow.clear(Palette.text, Palette.bg_void);
    const rows_narrow = drawTriHelixEmblem(&cb_narrow, 0, 0, 20, .truecolor);
    try std.testing.expectEqual(@as(usize, 1), rows_narrow);
    const plain_narrow = try cb_narrow.renderToPlainBuffer(a);
    defer a.free(plain_narrow);
    try std.testing.expect(std.mem.indexOf(u8, plain_narrow, "TriHelix") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain_narrow, "\u{2580}") == null);
}

test "CellBuffer drawBox and drawTextTruncated produce exact borders and ellipsis" {
    const a = std.testing.allocator;
    var cb = try CellBuffer.init(a, 20, 4);
    defer cb.deinit();
    cb.clear(Palette.text, Palette.bg_void);
    cb.drawBox(0, 0, 20, 4, "Test", Palette.border, Palette.text, Palette.bg_card);
    cb.drawTextTruncated(2, 1, 10, "VeryLongModelNameHere", Palette.text, Palette.bg_card, false, false);

    const plain = try cb.renderToPlainBuffer(a);
    defer a.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "\u{250c}\u{2500} Test") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "VeryLongM\u{2026}") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "\u{2514}") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "\u{2518}") != null);
}

test "Terminal unread input byte-drain buffer preserves consecutive keys without dropping bytes" {
    var tty = Terminal{
        .io = std.testing.io,
        .caps = .{
            .is_tty = false,
            .color_mode = .mono,
            .size = .{ .cols = 128, .rows = 36 },
            .no_color = true,
        },
        .alt_screen = false,
        .last_size = .{ .cols = 128, .rows = 36 },
    };

    // Single burst containing multiple arrow escapes, ASCII chars, and Shift+Tab
    tty.pushPendingBytes("\x1b[A\x1b[B\x1b[Cxy\x1b[Z");
    try std.testing.expectEqual(Key.up, tty.drainPendingKeys().?);
    try std.testing.expectEqual(Key.down, tty.drainPendingKeys().?);
    try std.testing.expectEqual(Key.right, tty.drainPendingKeys().?);
    try std.testing.expectEqual(Key{ .char = 'x' }, tty.drainPendingKeys().?);
    try std.testing.expectEqual(Key{ .char = 'y' }, tty.drainPendingKeys().?);
    try std.testing.expectEqual(Key.backtab, tty.drainPendingKeys().?);
    try std.testing.expect(tty.drainPendingKeys() == null);
    try std.testing.expectEqual(@as(usize, 0), tty.pending_len);

    // Split escape across two reads: trailing ESC from first burst completes in second burst
    tty.pushPendingBytes("j\x1b");
    try std.testing.expectEqual(Key{ .char = 'j' }, tty.drainPendingKeys().?);
    try std.testing.expect(tty.drainPendingKeys() == null);
    try std.testing.expectEqual(@as(usize, 1), tty.parser.len);

    tty.pushPendingBytes("[D\r");
    try std.testing.expectEqual(Key.left, tty.drainPendingKeys().?);
    try std.testing.expectEqual(Key.enter, tty.drainPendingKeys().?);
    try std.testing.expect(tty.drainPendingKeys() == null);
}

test "Terminal.open rejects non-TTY cleanly with error.NotATerminal" {
    if (!queryIsTty()) {
        try std.testing.expectError(error.NotATerminal, Terminal.open(std.testing.io, .{}));
    }
}
