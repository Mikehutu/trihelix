//! Clean-room Zig wrapper over the Apache-2.0 HRX C ABI (`hrx_runtime.h` + `hrx_amdxdna.h`).
//! Dynamically loads `hrx.dll` at runtime — zero MSVC, zero CMake, zero link-time `.lib`.

const std = @import("std");
const builtin = @import("builtin");

pub const is_windows = builtin.os.tag == .windows;
pub const is_linux = builtin.os.tag == .linux;
pub const is_supported = is_windows or is_linux;
pub const path_sep: u8 = if (is_windows) '\\' else '/';

pub const win = if (is_windows) struct {
    pub const HANDLE = *anyopaque;
    pub const HMODULE = *anyopaque;
    pub const BOOL = i32;
    pub const DWORD = u32;
    pub const GENERIC_READ: DWORD = 0x80000000;
    pub const GENERIC_WRITE: DWORD = 0x40000000;
    pub const FILE_SHARE_READ: DWORD = 0x00000001;
    pub const CREATE_ALWAYS: DWORD = 2;
    pub const OPEN_EXISTING: DWORD = 3;
    pub const MOVEFILE_REPLACE_EXISTING: DWORD = 0x00000001;
    pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    pub const STD_OUTPUT_HANDLE: DWORD = @bitCast(@as(i32, -11));
    pub const STD_ERROR_HANDLE: DWORD = @bitCast(@as(i32, -12));
    pub const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);

    pub extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?HMODULE;
    pub extern "kernel32" fn FreeLibrary(hLibModule: HMODULE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetProcAddress(hModule: HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*anyopaque;
    pub extern "kernel32" fn QueryPerformanceCounter(lpPerformanceCount: *i64) callconv(.winapi) BOOL;
    pub extern "kernel32" fn QueryPerformanceFrequency(lpFrequency: *i64) callconv(.winapi) BOOL;
    pub extern "kernel32" fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        dwShareMode: DWORD,
        lpSecurityAttributes: ?*anyopaque,
        dwCreationDisposition: DWORD,
        dwFlagsAndAttributes: DWORD,
        hTemplateFile: ?HANDLE,
    ) callconv(.winapi) HANDLE;
    pub extern "kernel32" fn CloseHandle(hObject: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) callconv(.winapi) BOOL;
    pub extern "kernel32" fn SetFilePointerEx(hFile: HANDLE, liDistanceToMove: i64, lpNewFilePointer: ?*i64, dwMoveMethod: DWORD) callconv(.winapi) BOOL;
    pub extern "kernel32" fn ReadFile(hFile: HANDLE, lpBuffer: [*]u8, nBytes: DWORD, lpRead: *DWORD, ov: ?*anyopaque) callconv(.winapi) BOOL;
    pub extern "kernel32" fn WriteFile(hFile: HANDLE, lpBuffer: [*]const u8, nBytes: DWORD, lpWritten: *DWORD, ov: ?*anyopaque) callconv(.winapi) BOOL;
    pub extern "kernel32" fn GetStdHandle(nStdHandle: DWORD) callconv(.winapi) ?HANDLE;
    pub extern "kernel32" fn GetEnvironmentVariableA(lpName: [*:0]const u8, lpBuffer: [*]u8, nSize: DWORD) callconv(.winapi) DWORD;
    pub extern "kernel32" fn VirtualAlloc(lpAddress: ?*anyopaque, dwSize: usize, flAllocationType: DWORD, flProtect: DWORD) callconv(.winapi) ?*anyopaque;
    pub extern "kernel32" fn VirtualFree(lpAddress: *anyopaque, dwSize: usize, dwFreeType: DWORD) callconv(.winapi) BOOL;
    pub extern "kernel32" fn CreateFileMappingA(hFile: HANDLE, lpAttributes: ?*anyopaque, flProtect: DWORD, dwMaximumSizeHigh: DWORD, dwMaximumSizeLow: DWORD, lpName: ?[*:0]const u8) callconv(.winapi) ?HANDLE;
    pub extern "kernel32" fn MapViewOfFile(hFileMappingObject: HANDLE, dwDesiredAccess: DWORD, dwFileOffsetHigh: DWORD, dwFileOffsetLow: DWORD, dwNumberOfBytesToMap: usize) callconv(.winapi) ?*anyopaque;
    pub extern "kernel32" fn UnmapViewOfFile(lpBaseAddress: *const anyopaque) callconv(.winapi) BOOL;
    pub extern "kernel32" fn MoveFileExA(lpExistingFileName: [*:0]const u8, lpNewFileName: [*:0]const u8, dwFlags: DWORD) callconv(.winapi) BOOL;
    pub extern "kernel32" fn SwitchToThread() callconv(.winapi) BOOL;
    pub extern "kernel32" fn Sleep(dwMilliseconds: DWORD) callconv(.winapi) void;
    pub extern "kernel32" fn CreateEventA(lpEventAttributes: ?*anyopaque, bManualReset: BOOL, bInitialState: BOOL, lpName: ?[*:0]const u8) callconv(.winapi) ?HANDLE;
    pub extern "kernel32" fn SetEvent(hEvent: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn ResetEvent(hEvent: HANDLE) callconv(.winapi) BOOL;
    pub extern "kernel32" fn WaitForSingleObject(hHandle: HANDLE, dwMilliseconds: DWORD) callconv(.winapi) DWORD;
    pub const WIN32_MEMORY_RANGE_ENTRY = extern struct {
        VirtualAddress: ?*anyopaque,
        NumberOfBytes: usize,
    };
    pub extern "kernel32" fn GetCurrentProcess() callconv(.winapi) HANDLE;
    pub extern "kernel32" fn PrefetchVirtualMemory(
        hProcess: HANDLE,
        NumberOfEntries: usize,
        VirtualAddresses: [*]WIN32_MEMORY_RANGE_ENTRY,
        Flags: DWORD,
    ) callconv(.winapi) BOOL;
    pub const INFINITE: DWORD = 0xFFFF_FFFF;
    pub const FILE_BEGIN: DWORD = 0;
    pub const MEM_COMMIT: DWORD = 0x1000;
    pub const MEM_RESERVE: DWORD = 0x2000;
    pub const MEM_RELEASE: DWORD = 0x8000;
    pub const PAGE_READONLY: DWORD = 0x02;
    pub const PAGE_READWRITE: DWORD = 0x04;
    pub const FILE_MAP_READ: DWORD = 0x0004;
} else struct {
    // POSIX (Linux x86_64) compatibility layer matching the minimal Win32 surface used across TriHelix.
    pub const HANDLE = *anyopaque;
    pub const HMODULE = *anyopaque;
    pub const BOOL = i32;
    pub const DWORD = u32;
    pub const GENERIC_READ: DWORD = 0x80000000;
    pub const GENERIC_WRITE: DWORD = 0x40000000;
    pub const FILE_SHARE_READ: DWORD = 0x00000001;
    pub const CREATE_ALWAYS: DWORD = 2;
    pub const OPEN_EXISTING: DWORD = 3;
    pub const MOVEFILE_REPLACE_EXISTING: DWORD = 0x00000001;
    pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x00000080;
    pub const STD_OUTPUT_HANDLE: DWORD = @bitCast(@as(i32, -11));
    pub const STD_ERROR_HANDLE: DWORD = @bitCast(@as(i32, -12));
    pub const INVALID_HANDLE_VALUE: usize = std.math.maxInt(usize);
    pub const INFINITE: DWORD = 0xFFFF_FFFF;
    pub const FILE_BEGIN: DWORD = 0;
    pub const MEM_COMMIT: DWORD = 0x1000;
    pub const MEM_RESERVE: DWORD = 0x2000;
    pub const MEM_RELEASE: DWORD = 0x8000;
    pub const PAGE_READONLY: DWORD = 0x02;
    pub const PAGE_READWRITE: DWORD = 0x04;
    pub const FILE_MAP_READ: DWORD = 0x0004;

    pub const WIN32_MEMORY_RANGE_ENTRY = extern struct {
        VirtualAddress: ?*anyopaque,
        NumberOfBytes: usize,
    };

    const FD_BASE: usize = 0x1000;
    const FD_MAX: usize = 0x10_0000;
    const HANDLE_MAGIC: u64 = 0x5452_4948_454C_4958;
    const HandleKind = enum(u32) { mapping, event };

    const PosixHandleHeader = extern struct {
        magic: u64 = HANDLE_MAGIC,
        kind: HandleKind,
    };

    const PosixMapping = extern struct {
        magic: u64 = HANDLE_MAGIC,
        kind: HandleKind = .mapping,
        fd: c_int,
        size: usize,
    };

    const PosixEvent = extern struct {
        magic: u64 = HANDLE_MAGIC,
        kind: HandleKind = .event,
        mutex: std.c.pthread_mutex_t = .{},
        cond: std.c.pthread_cond_t = .{},
        signaled: bool = false,
        manual_reset: bool = true,
    };

    const MapRec = struct { ptr: usize = 0, len: usize = 0 };
    var map_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
    var inline_map_recs: [512]MapRec = @splat(.{});
    var dyn_map_recs: []MapRec = &.{};

    fn lockMaps() void {
        while (map_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }
    fn unlockMaps() void {
        map_lock.store(0, .release);
    }

    fn activeMapRecs() []MapRec {
        return if (dyn_map_recs.len > 0) dyn_map_recs else &inline_map_recs;
    }

    fn recordMap(ptr: usize, len: usize) bool {
        lockMaps();
        defer unlockMaps();
        const recs = activeMapRecs();
        for (recs) |*r| {
            if (r.ptr == 0) {
                r.* = .{ .ptr = ptr, .len = len };
                return true;
            }
        }
        const new_cap = recs.len * 2;
        const grown = std.heap.c_allocator.alloc(MapRec, new_cap) catch return false;
        @memcpy(grown[0..recs.len], recs);
        @memset(grown[recs.len..], .{});
        grown[recs.len] = .{ .ptr = ptr, .len = len };
        if (dyn_map_recs.len > 0) {
            std.heap.c_allocator.free(dyn_map_recs);
        }
        dyn_map_recs = grown;
        return true;
    }

    fn takeMap(ptr: usize) ?usize {
        lockMaps();
        defer unlockMaps();
        for (activeMapRecs()) |*r| {
            if (r.ptr == ptr) {
                const l = r.len;
                r.* = .{};
                return l;
            }
        }
        return null;
    }

    extern "c" fn dlopen(filename: ?[*:0]const u8, flags: c_int) ?*anyopaque;
    extern "c" fn dlclose(handle: *anyopaque) c_int;
    extern "c" fn dlsym(handle: *anyopaque, symbol: [*:0]const u8) ?*anyopaque;
    extern "c" fn sched_yield() c_int;
    extern "c" fn pthread_mutex_init(m: *std.c.pthread_mutex_t, attr: ?*const anyopaque) c_int;
    extern "c" fn pthread_mutex_destroy(m: *std.c.pthread_mutex_t) c_int;
    extern "c" fn pthread_mutex_lock(m: *std.c.pthread_mutex_t) c_int;
    extern "c" fn pthread_mutex_unlock(m: *std.c.pthread_mutex_t) c_int;
    extern "c" fn pthread_cond_init(c: *std.c.pthread_cond_t, attr: ?*const anyopaque) c_int;
    extern "c" fn pthread_cond_destroy(c: *std.c.pthread_cond_t) c_int;
    extern "c" fn pthread_cond_signal(c: *std.c.pthread_cond_t) c_int;
    extern "c" fn pthread_cond_broadcast(c: *std.c.pthread_cond_t) c_int;
    extern "c" fn pthread_cond_wait(c: *std.c.pthread_cond_t, m: *std.c.pthread_mutex_t) c_int;
    extern "c" fn pthread_cond_timedwait(c: *std.c.pthread_cond_t, m: *std.c.pthread_mutex_t, abstime: *const std.c.timespec) c_int;

    fn normalizePath(src: [*:0]const u8, buf: *[4096]u8) [*:0]const u8 {
        const s = std.mem.span(src);
        if (s.len >= buf.len) return src;
        for (s, 0..) |ch, i| buf[i] = if (ch == '\\') '/' else ch;
        buf[s.len] = 0;
        return @ptrCast(buf);
    }

    fn handleToFd(h: HANDLE) ?c_int {
        const v = @intFromPtr(h);
        if (v >= FD_BASE and v < FD_MAX) return @intCast(v - FD_BASE);
        return null;
    }

    pub fn LoadLibraryA(lpLibFileName: [*:0]const u8) ?HMODULE {
        var pbuf: [4096]u8 = undefined;
        const p = normalizePath(lpLibFileName, &pbuf);
        const RTLD_NOW: c_int = 2;
        return dlopen(p, RTLD_NOW);
    }

    pub fn FreeLibrary(hLibModule: HMODULE) BOOL {
        return if (dlclose(hLibModule) == 0) 1 else 0;
    }

    pub fn GetProcAddress(hModule: HMODULE, lpProcName: [*:0]const u8) ?*anyopaque {
        return dlsym(hModule, lpProcName);
    }

    pub fn QueryPerformanceCounter(lpPerformanceCount: *i64) BOOL {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 0 };
        if (std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts) != 0) {
            lpPerformanceCount.* = 0;
            return 0;
        }
        lpPerformanceCount.* = @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
        return 1;
    }

    pub fn QueryPerformanceFrequency(lpFrequency: *i64) BOOL {
        lpFrequency.* = 1_000_000_000;
        return 1;
    }

    pub fn CreateFileA(
        lpFileName: [*:0]const u8,
        dwDesiredAccess: DWORD,
        _: DWORD,
        _: ?*anyopaque,
        dwCreationDisposition: DWORD,
        _: DWORD,
        _: ?HANDLE,
    ) HANDLE {
        var pbuf: [4096]u8 = undefined;
        const p = normalizePath(lpFileName, &pbuf);
        const want_w = (dwDesiredAccess & GENERIC_WRITE) != 0;
        const want_r = (dwDesiredAccess & GENERIC_READ) != 0;
        var oflags: std.c.O = .{
            .ACCMODE = if (want_w and want_r) .RDWR else if (want_w) .WRONLY else .RDONLY,
        };
        if (dwCreationDisposition == CREATE_ALWAYS) {
            oflags.CREAT = true;
            oflags.TRUNC = true;
        }
        const fd = std.c.open(p, oflags, @as(std.c.mode_t, 0o644));
        if (fd < 0) return @ptrFromInt(INVALID_HANDLE_VALUE);
        return @ptrFromInt(FD_BASE + @as(usize, @intCast(fd)));
    }

    pub fn CloseHandle(hObject: HANDLE) BOOL {
        const v = @intFromPtr(hObject);
        if (v == INVALID_HANDLE_VALUE or v == 0) return 0;
        if (v == FD_BASE + 1) return 1; // stdout
        if (v >= FD_BASE and v < FD_MAX) {
            return if (std.c.close(@intCast(v - FD_BASE)) == 0) 1 else 0;
        }
        const hdr: *const PosixHandleHeader = @ptrCast(@alignCast(hObject));
        if (hdr.magic != HANDLE_MAGIC) return 0;
        switch (hdr.kind) {
            .mapping => {
                const m: *PosixMapping = @ptrCast(@alignCast(hObject));
                std.heap.c_allocator.destroy(m);
                return 1;
            },
            .event => {
                const ev: *PosixEvent = @ptrCast(@alignCast(hObject));
                _ = pthread_cond_destroy(&ev.cond);
                _ = pthread_mutex_destroy(&ev.mutex);
                std.heap.c_allocator.destroy(ev);
                return 1;
            },
        }
    }

    pub fn GetFileSizeEx(hFile: HANDLE, lpFileSize: *i64) BOOL {
        const fd = handleToFd(hFile) orelse return 0;
        const cur = std.c.lseek(fd, 0, std.c.SEEK.CUR);
        if (cur < 0) return 0;
        const end = std.c.lseek(fd, 0, std.c.SEEK.END);
        _ = std.c.lseek(fd, cur, std.c.SEEK.SET);
        if (end < 0) return 0;
        lpFileSize.* = @intCast(end);
        return 1;
    }

    pub fn SetFilePointerEx(hFile: HANDLE, liDistanceToMove: i64, lpNewFilePointer: ?*i64, dwMoveMethod: DWORD) BOOL {
        const fd = handleToFd(hFile) orelse return 0;
        const whence: c_int = switch (dwMoveMethod) {
            0 => std.c.SEEK.SET,
            1 => std.c.SEEK.CUR,
            2 => std.c.SEEK.END,
            else => std.c.SEEK.SET,
        };
        const pos = std.c.lseek(fd, @intCast(liDistanceToMove), whence);
        if (pos < 0) return 0;
        if (lpNewFilePointer) |np| np.* = @intCast(pos);
        return 1;
    }

    pub fn ReadFile(hFile: HANDLE, lpBuffer: [*]u8, nBytes: DWORD, lpRead: *DWORD, _: ?*anyopaque) BOOL {
        const fd = handleToFd(hFile) orelse {
            lpRead.* = 0;
            return 0;
        };
        const n = std.c.read(fd, lpBuffer, nBytes);
        if (n < 0) {
            lpRead.* = 0;
            return 0;
        }
        lpRead.* = @intCast(n);
        return 1;
    }

    pub fn WriteFile(hFile: HANDLE, lpBuffer: [*]const u8, nBytes: DWORD, lpWritten: *DWORD, _: ?*anyopaque) BOOL {
        const fd = handleToFd(hFile) orelse {
            lpWritten.* = 0;
            return 0;
        };
        const n = std.c.write(fd, lpBuffer, nBytes);
        if (n < 0) {
            lpWritten.* = 0;
            return 0;
        }
        lpWritten.* = @intCast(n);
        return 1;
    }

    pub fn GetStdHandle(nStdHandle: DWORD) ?HANDLE {
        if (nStdHandle == STD_OUTPUT_HANDLE) return @ptrFromInt(FD_BASE + 1);
        return @ptrFromInt(FD_BASE + 2);
    }

    pub fn GetEnvironmentVariableA(lpName: [*:0]const u8, lpBuffer: [*]u8, nSize: DWORD) DWORD {
        const raw = std.c.getenv(lpName) orelse return 0;
        const s = std.mem.span(raw);
        if (s.len == 0) return 0;
        if (s.len >= nSize) return @intCast(s.len + 1);
        @memcpy(lpBuffer[0..s.len], s);
        lpBuffer[s.len] = 0;
        return @intCast(s.len);
    }

    pub fn VirtualAlloc(_: ?*anyopaque, dwSize: usize, _: DWORD, _: DWORD) ?*anyopaque {
        if (dwSize == 0) return null;
        const ptr = std.c.mmap(null, dwSize, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        if (ptr == std.c.MAP_FAILED) return null;
        if (!recordMap(@intFromPtr(ptr), dwSize)) {
            _ = std.c.munmap(@alignCast(ptr), dwSize);
            return null;
        }
        return ptr;
    }

    pub fn VirtualFree(lpAddress: *anyopaque, _: usize, _: DWORD) BOOL {
        const len = takeMap(@intFromPtr(lpAddress)) orelse return 0;
        return if (std.c.munmap(@alignCast(lpAddress), len) == 0) 1 else 0;
    }

    pub fn CreateFileMappingA(hFile: HANDLE, _: ?*anyopaque, _: DWORD, _: DWORD, _: DWORD, _: ?[*:0]const u8) ?HANDLE {
        const fd = handleToFd(hFile) orelse return null;
        var fsz: i64 = 0;
        if (GetFileSizeEx(hFile, &fsz) == 0 or fsz <= 0) return null;
        const m = std.heap.c_allocator.create(PosixMapping) catch return null;
        m.* = .{ .fd = fd, .size = @intCast(fsz) };
        return @ptrCast(m);
    }

    pub fn MapViewOfFile(hFileMappingObject: HANDLE, _: DWORD, dwFileOffsetHigh: DWORD, dwFileOffsetLow: DWORD, dwNumberOfBytesToMap: usize) ?*anyopaque {
        const m: *PosixMapping = @ptrCast(@alignCast(hFileMappingObject));
        if (m.magic != HANDLE_MAGIC or m.kind != .mapping) return null;
        const off: usize = (@as(usize, dwFileOffsetHigh) << 32) | @as(usize, dwFileOffsetLow);
        if (off >= m.size) return null;
        const len = if (dwNumberOfBytesToMap == 0) (m.size - off) else @min(dwNumberOfBytesToMap, m.size - off);
        const ptr = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, m.fd, @intCast(off));
        if (ptr == std.c.MAP_FAILED) return null;
        if (!recordMap(@intFromPtr(ptr), len)) {
            _ = std.c.munmap(@alignCast(ptr), len);
            return null;
        }
        return ptr;
    }

    pub fn UnmapViewOfFile(lpBaseAddress: *const anyopaque) BOOL {
        const len = takeMap(@intFromPtr(lpBaseAddress)) orelse return 0;
        return if (std.c.munmap(@alignCast(@constCast(lpBaseAddress)), len) == 0) 1 else 0;
    }

    pub fn MoveFileExA(lpExistingFileName: [*:0]const u8, lpNewFileName: [*:0]const u8, _: DWORD) BOOL {
        var b1: [4096]u8 = undefined;
        var b2: [4096]u8 = undefined;
        const p1 = normalizePath(lpExistingFileName, &b1);
        const p2 = normalizePath(lpNewFileName, &b2);
        return if (std.c.rename(p1, p2) == 0) 1 else 0;
    }

    pub fn SwitchToThread() BOOL {
        return if (sched_yield() == 0) 1 else 0;
    }

    pub fn Sleep(dwMilliseconds: DWORD) void {
        var req = std.c.timespec{
            .sec = @intCast(dwMilliseconds / 1000),
            .nsec = @intCast((dwMilliseconds % 1000) * 1_000_000),
        };
        _ = std.c.nanosleep(&req, null);
    }

    pub fn CreateEventA(_: ?*anyopaque, bManualReset: BOOL, bInitialState: BOOL, _: ?[*:0]const u8) ?HANDLE {
        const ev = std.heap.c_allocator.create(PosixEvent) catch return null;
        ev.* = .{
            .signaled = bInitialState != 0,
            .manual_reset = bManualReset != 0,
        };
        _ = pthread_mutex_init(&ev.mutex, null);
        _ = pthread_cond_init(&ev.cond, null);
        return @ptrCast(ev);
    }

    pub fn SetEvent(hEvent: HANDLE) BOOL {
        const ev: *PosixEvent = @ptrCast(@alignCast(hEvent));
        _ = pthread_mutex_lock(&ev.mutex);
        ev.signaled = true;
        if (ev.manual_reset) {
            _ = pthread_cond_broadcast(&ev.cond);
        } else {
            _ = pthread_cond_signal(&ev.cond);
        }
        _ = pthread_mutex_unlock(&ev.mutex);
        return 1;
    }

    pub fn ResetEvent(hEvent: HANDLE) BOOL {
        const ev: *PosixEvent = @ptrCast(@alignCast(hEvent));
        _ = pthread_mutex_lock(&ev.mutex);
        ev.signaled = false;
        _ = pthread_mutex_unlock(&ev.mutex);
        return 1;
    }

    pub fn WaitForSingleObject(hHandle: HANDLE, dwMilliseconds: DWORD) DWORD {
        const ev: *PosixEvent = @ptrCast(@alignCast(hHandle));
        _ = pthread_mutex_lock(&ev.mutex);
        defer _ = pthread_mutex_unlock(&ev.mutex);
        if (dwMilliseconds == INFINITE) {
            while (!ev.signaled) {
                _ = pthread_cond_wait(&ev.cond, &ev.mutex);
            }
            if (!ev.manual_reset) ev.signaled = false;
            return 0;
        }
        if (ev.signaled) {
            if (!ev.manual_reset) ev.signaled = false;
            return 0;
        }
        if (dwMilliseconds == 0) return 258; // WAIT_TIMEOUT
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 0 };
        _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
        const add_ns: i64 = @as(i64, dwMilliseconds) * 1_000_000;
        const tot_ns: i64 = @as(i64, @intCast(ts.nsec)) + add_ns;
        ts.sec += @intCast(@divTrunc(tot_ns, 1_000_000_000));
        ts.nsec = @intCast(@mod(tot_ns, 1_000_000_000));
        while (!ev.signaled) {
            const rc = pthread_cond_timedwait(&ev.cond, &ev.mutex, &ts);
            if (rc != 0) break;
        }
        if (ev.signaled) {
            if (!ev.manual_reset) ev.signaled = false;
            return 0;
        }
        return 258; // WAIT_TIMEOUT
    }

    pub fn GetCurrentProcess() HANDLE {
        return @ptrFromInt(FD_BASE + 1);
    }

    pub fn PrefetchVirtualMemory(
        _: HANDLE,
        NumberOfEntries: usize,
        VirtualAddresses: [*]WIN32_MEMORY_RANGE_ENTRY,
        _: DWORD,
    ) BOOL {
        for (0..NumberOfEntries) |i| {
            const raw = VirtualAddresses[i].VirtualAddress orelse continue;
            const n = VirtualAddresses[i].NumberOfBytes;
            if (n == 0) continue;
            const addr = @intFromPtr(raw);
            const aligned = addr & ~@as(usize, 4095);
            const len = (addr - aligned) + n;
            _ = std.c.madvise(@ptrFromInt(aligned), len, std.c.MADV.WILLNEED);
        }
        return 1;
    }
};

pub const Status = ?*anyopaque;
pub const Handle = ?*anyopaque;

// Memory & buffer flags (mirror hrx_runtime.h / IREE HAL).
pub const MEMORY_TYPE_DEVICE_LOCAL: u32 = 0x00000001;
pub const MEMORY_TYPE_HOST_VISIBLE: u32 = 0x00000002;
pub const MEMORY_TYPE_HOST_COHERENT: u32 = 0x00000004;
pub const MEMORY_TYPE_HOST_CACHED: u32 = 0x00000008;
pub const MEMORY_TYPE_DEVICE_VISIBLE: u32 = 0x00000010;
pub const MEMORY_TYPE_DEFAULT_NPU: u32 = MEMORY_TYPE_HOST_VISIBLE | MEMORY_TYPE_HOST_CACHED | MEMORY_TYPE_DEVICE_VISIBLE;

pub const BUFFER_USAGE_DEFAULT: u32 = 0x00000C03;
pub const BUFFER_USAGE_MAPPING_SCOPED: u32 = 0x01000000;
pub const BUFFER_USAGE_MAPPING_PERSISTENT: u32 = 0x02000000;
pub const BUFFER_USAGE_PERSISTENT_NPU: u32 = BUFFER_USAGE_DEFAULT | BUFFER_USAGE_MAPPING_PERSISTENT;

pub const MAPPING_MODE_SCOPED: u32 = 0x00000001;
pub const MAPPING_MODE_PERSISTENT: u32 = 0x00000002;
pub const MAP_READ: u32 = 0x01;
pub const MAP_WRITE: u32 = 0x02;

pub const BufferParams = extern struct {
    usage: u32 = BUFFER_USAGE_DEFAULT,
    access: u32 = 0x03, // READ | WRITE
    type: u32 = MEMORY_TYPE_DEFAULT_NPU,
};

pub const DispatchConfig = extern struct {
    workgroup_count: [3]u32 = .{ 1, 1, 1 },
    workgroup_size: [3]u32 = .{ 1, 1, 1 },
    subgroup_size: u32 = 0,
};

pub const BufferRef = extern struct {
    buffer: Handle = null,
    offset: usize = 0,
    length: usize = 0,
};

pub const ConstByteSpan = extern struct {
    data: ?*const anyopaque = null,
    data_length: usize = 0,
};

pub const StringView = extern struct {
    data: ?[*:0]const u8 = null,
    size: usize = 0,
};

pub const AmdxdnaRun = extern struct {
    record_length: u32 = @sizeOf(AmdxdnaRun),
    abi_version: u32 = 0,
    transaction: ConstByteSpan = .{},
    data_payload: ConstByteSpan = .{},
};

pub const AmdxdnaEntryPoint = extern struct {
    record_length: u32 = @sizeOf(AmdxdnaEntryPoint),
    abi_version: u32 = 0,
    name: StringView = .{},
    context_mode: u32 = 0,
    xclbin_ordinal: u32 = 0,
    pdi_ordinal: u32 = 0,
    source_line: u32 = 0,
    source_file: StringView = .{},
    runs: ?*const AmdxdnaRun = null,
    run_count: usize = 0,
};

pub const AmdxdnaCreateParams = extern struct {
    record_length: u32 = @sizeOf(AmdxdnaCreateParams),
    abi_version: u32 = 0,
    flags: u32 = 0,
    reserved: u32 = 0,
    xclbins: ?*const ConstByteSpan = null,
    xclbin_count: usize = 0,
    entry_points: ?*const AmdxdnaEntryPoint = null,
    entry_point_count: usize = 0,
};

pub const Api = struct {
    lib_handle: ?*anyopaque = null,
    runtime_version: *const fn (*c_int, *c_int, *c_int) callconv(.c) void,
    gpu_init: *const fn (u32) callconv(.c) Status,
    gpu_shutdown: *const fn () callconv(.c) Status,
    gpu_device_count: *const fn (*c_int) callconv(.c) Status,
    gpu_device_get: *const fn (c_int, *Handle) callconv(.c) Status,
    device_allocator: *const fn (Handle) callconv(.c) Handle,
    allocator_import_buffer: *const fn (Handle, BufferParams, *anyopaque, usize, *Handle) callconv(.c) Status,
    stream_create: *const fn (Handle, u32, *Handle) callconv(.c) Status,
    stream_release: *const fn (Handle) callconv(.c) void,
    stream_synchronize: *const fn (Handle) callconv(.c) Status,
    stream_flush: *const fn (Handle) callconv(.c) Status,
    stream_execution_barrier: *const fn (Handle) callconv(.c) Status,
    buffer_allocate: *const fn (Handle, usize, u32, u32, *Handle) callconv(.c) Status,
    buffer_release: *const fn (Handle) callconv(.c) void,
    buffer_map_with_mode: *const fn (Handle, u32, u32, usize, usize, *?*anyopaque) callconv(.c) Status,
    buffer_unmap: *const fn (Handle) callconv(.c) Status,
    buffer_flush_range: *const fn (Handle, usize, usize) callconv(.c) Status,
    buffer_invalidate_range: *const fn (Handle, usize, usize) callconv(.c) Status,
    amdxdna_executable_create: *const fn (Handle, *const AmdxdnaCreateParams, *Handle) callconv(.c) Status,
    executable_lookup_export_by_name: *const fn (Handle, [*:0]const u8, *u32) callconv(.c) Status,
    executable_release: *const fn (Handle) callconv(.c) void,
    stream_dispatch: *const fn (Handle, Handle, u32, *const DispatchConfig, ?*const anyopaque, usize, [*]const BufferRef, usize, u32) callconv(.c) Status,
    status_to_string: *const fn (Status, *?[*:0]u8, *usize) callconv(.c) Status,
    status_free_message: *const fn (?[*:0]u8) callconv(.c) void,
    status_ignore: *const fn (Status) callconv(.c) void,

    pub fn load(dll_path: [*:0]const u8) !Api {
        if (comptime !is_supported) return error.UnsupportedPlatform;
        const h = win.LoadLibraryA(dll_path) orelse return error.LoadLibraryFailed;
        return .{
            .lib_handle = h,
            .runtime_version = try sym(h, *const fn (*c_int, *c_int, *c_int) callconv(.c) void, "hrx_runtime_version"),
            .gpu_init = try sym(h, *const fn (u32) callconv(.c) Status, "hrx_gpu_initialize"),
            .gpu_shutdown = try sym(h, *const fn () callconv(.c) Status, "hrx_gpu_shutdown"),
            .gpu_device_count = try sym(h, *const fn (*c_int) callconv(.c) Status, "hrx_gpu_device_count"),
            .gpu_device_get = try sym(h, *const fn (c_int, *Handle) callconv(.c) Status, "hrx_gpu_device_get"),
            .device_allocator = try sym(h, *const fn (Handle) callconv(.c) Handle, "hrx_device_allocator"),
            .allocator_import_buffer = try sym(h, *const fn (Handle, BufferParams, *anyopaque, usize, *Handle) callconv(.c) Status, "hrx_allocator_import_buffer"),
            .stream_create = try sym(h, *const fn (Handle, u32, *Handle) callconv(.c) Status, "hrx_stream_create"),
            .stream_release = try sym(h, *const fn (Handle) callconv(.c) void, "hrx_stream_release"),
            .stream_synchronize = try sym(h, *const fn (Handle) callconv(.c) Status, "hrx_stream_synchronize"),
            .stream_flush = try sym(h, *const fn (Handle) callconv(.c) Status, "hrx_stream_flush"),
            .stream_execution_barrier = try sym(h, *const fn (Handle) callconv(.c) Status, "hrx_stream_execution_barrier"),
            .buffer_allocate = try sym(h, *const fn (Handle, usize, u32, u32, *Handle) callconv(.c) Status, "hrx_buffer_allocate"),
            .buffer_release = try sym(h, *const fn (Handle) callconv(.c) void, "hrx_buffer_release"),
            .buffer_map_with_mode = try sym(h, *const fn (Handle, u32, u32, usize, usize, *?*anyopaque) callconv(.c) Status, "hrx_buffer_map_with_mode"),
            .buffer_unmap = try sym(h, *const fn (Handle) callconv(.c) Status, "hrx_buffer_unmap"),
            .buffer_flush_range = try sym(h, *const fn (Handle, usize, usize) callconv(.c) Status, "hrx_buffer_flush_range"),
            .buffer_invalidate_range = try sym(h, *const fn (Handle, usize, usize) callconv(.c) Status, "hrx_buffer_invalidate_range"),
            .amdxdna_executable_create = try sym(h, *const fn (Handle, *const AmdxdnaCreateParams, *Handle) callconv(.c) Status, "hrx_amdxdna_executable_create"),
            .executable_lookup_export_by_name = try sym(h, *const fn (Handle, [*:0]const u8, *u32) callconv(.c) Status, "hrx_executable_lookup_export_by_name"),
            .executable_release = try sym(h, *const fn (Handle) callconv(.c) void, "hrx_executable_release"),
            .stream_dispatch = try sym(h, *const fn (Handle, Handle, u32, *const DispatchConfig, ?*const anyopaque, usize, [*]const BufferRef, usize, u32) callconv(.c) Status, "hrx_stream_dispatch"),
            .status_to_string = try sym(h, *const fn (Status, *?[*:0]u8, *usize) callconv(.c) Status, "hrx_status_to_string"),
            .status_free_message = try sym(h, *const fn (?[*:0]u8) callconv(.c) void, "hrx_status_free_message"),
            .status_ignore = try sym(h, *const fn (Status) callconv(.c) void, "hrx_status_ignore"),
        };
    }

    pub fn unload(self: *Api) void {
        if (comptime is_supported) {
            if (self.lib_handle) |h| {
                _ = win.FreeLibrary(h);
                self.lib_handle = null;
            }
        }
    }

    fn sym(h: win.HMODULE, comptime T: type, name: [*:0]const u8) !T {
        const p = win.GetProcAddress(h, name) orelse return error.MissingSymbol;
        return @ptrCast(@alignCast(p));
    }

    var g_err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);
    var g_last_err_buf: [512]u8 = @splat(0);
    var g_last_err_len: usize = 0;
    var g_last_err_seq: u64 = 0;
    var g_suppress_stderr_log: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

    fn lockErr() void {
        while (g_err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }

    fn unlockErr() void {
        g_err_lock.store(0, .release);
    }

    fn writeStderr(s: []const u8) void {
        if (comptime !is_supported) return;
        if (win.GetStdHandle(win.STD_ERROR_HANDLE)) |h| {
            var w: win.DWORD = 0;
            _ = win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
        }
    }

    pub fn recordError(op: []const u8, msg: []const u8) void {
        var fmt_buf: [512]u8 = undefined;
        const combined = if (op.len > 0)
            std.fmt.bufPrint(&fmt_buf, "{s}: {s}", .{ op, msg }) catch blk: {
                const n = @min(msg.len, fmt_buf.len);
                @memcpy(fmt_buf[0..n], msg[0..n]);
                break :blk fmt_buf[0..n];
            }
        else blk: {
            const n = @min(msg.len, fmt_buf.len);
            @memcpy(fmt_buf[0..n], msg[0..n]);
            break :blk fmt_buf[0..n];
        };

        lockErr();
        const copy_n = @min(combined.len, g_last_err_buf.len);
        @memcpy(g_last_err_buf[0..copy_n], combined[0..copy_n]);
        g_last_err_len = copy_n;
        g_last_err_seq +%= 1;
        unlockErr();

        if (g_suppress_stderr_log.load(.acquire) == 0) {
            var log_buf: [600]u8 = undefined;
            const line = if (op.len > 0)
                std.fmt.bufPrint(&log_buf, "[hrx] ERROR ({s}): {s}\n", .{ op, msg }) catch return
            else
                std.fmt.bufPrint(&log_buf, "[hrx] ERROR: {s}\n", .{msg}) catch return;
            writeStderr(line);
        }
    }

    pub fn lastError(out_buf: []u8) []const u8 {
        lockErr();
        defer unlockErr();
        const n = @min(g_last_err_len, out_buf.len);
        if (n > 0) @memcpy(out_buf[0..n], g_last_err_buf[0..n]);
        return out_buf[0..n];
    }

    pub fn lastErrorSeq() u64 {
        lockErr();
        defer unlockErr();
        return g_last_err_seq;
    }

    pub fn clearLastError() void {
        lockErr();
        defer unlockErr();
        g_last_err_len = 0;
    }

    pub fn check(self: *const Api, st: Status) !void {
        return self.checkOp("hrx", st);
    }

    pub fn checkOp(self: *const Api, op: []const u8, st: Status) !void {
        if (st == null) return;
        var msg_buf: [512]u8 = undefined;
        const msg = self.formatError(st, &msg_buf);
        Api.recordError(op, msg);
        return error.HrxFailed;
    }

    pub fn formatError(self: *const Api, st: Status, out_buf: []u8) []const u8 {
        if (st == null) return "OK";
        var msg: ?[*:0]u8 = null;
        var len: usize = 0;
        const st2 = self.status_to_string(st, &msg, &len);
        defer self.status_ignore(st);
        if (st2 == null and msg != null) {
            defer self.status_free_message(msg);
            const n = @min(len, out_buf.len);
            @memcpy(out_buf[0..n], msg.?[0..n]);
            return out_buf[0..n];
        }
        if (st2 != null) self.status_ignore(st2);
        return "HRX error (no message)";
    }
};

/// High-level persistent NPU buffer (maps once, direction-aware flush/invalidate).
pub const Buffer = struct {
    api: *const Api,
    handle: Handle,
    ptr: [*]u8,
    len: usize,
    is_mapped: bool,

    pub fn allocPersistent(api: *const Api, stream: Handle, size: usize) !Buffer {
        var h: Handle = null;
        try api.checkOp("buffer_allocate", api.buffer_allocate(stream, size, MEMORY_TYPE_DEFAULT_NPU, BUFFER_USAGE_PERSISTENT_NPU, &h));
        errdefer api.buffer_release(h);
        var raw: ?*anyopaque = null;
        try api.checkOp("buffer_map_with_mode", api.buffer_map_with_mode(h, MAPPING_MODE_PERSISTENT, MAP_READ | MAP_WRITE, 0, size, &raw));
        return .{
            .api = api,
            .handle = h,
            .ptr = @ptrCast(raw.?),
            .len = size,
            .is_mapped = true,
        };
    }

    /// Zero-copy import of an existing host-visible buffer (e.g., Vulkan HOST_VISIBLE or CPU-RAM slice).
    pub fn importHost(api: *const Api, device: Handle, host_ptr: [*]u8, size: usize) !Buffer {
        const alloc = api.device_allocator(device);
        var h: Handle = null;
        const params = BufferParams{};
        try api.checkOp("allocator_import_buffer", api.allocator_import_buffer(alloc, params, @ptrCast(host_ptr), size, &h));
        return .{
            .api = api,
            .handle = h,
            .ptr = host_ptr,
            .len = size,
            .is_mapped = false,
        };
    }

    pub fn deinit(self: *Buffer) void {
        if (self.is_mapped) {
            _ = self.api.buffer_unmap(self.handle);
        }
        self.api.buffer_release(self.handle);
    }

    pub fn bytes(self: *const Buffer) []u8 {
        return self.ptr[0..self.len];
    }

    pub fn flush(self: *const Buffer) !void {
        try self.api.checkOp("buffer_flush_range", self.api.buffer_flush_range(self.handle, 0, self.len));
    }

    pub fn flushRange(self: *const Buffer, offset: usize, length: usize) !void {
        try self.api.checkOp("buffer_flush_range", self.api.buffer_flush_range(self.handle, offset, length));
    }

    pub fn invalidate(self: *const Buffer) !void {
        try self.api.checkOp("buffer_invalidate_range", self.api.buffer_invalidate_range(self.handle, 0, self.len));
    }

    pub fn invalidateRange(self: *const Buffer, offset: usize, length: usize) !void {
        try self.api.checkOp("buffer_invalidate_range", self.api.buffer_invalidate_range(self.handle, offset, length));
    }

    pub fn ref(self: *const Buffer) BufferRef {
        return .{ .buffer = self.handle, .offset = 0, .length = self.len };
    }

    pub fn refSlice(self: *const Buffer, offset: usize, length: usize) BufferRef {
        return .{ .buffer = self.handle, .offset = offset, .length = length };
    }
};

/// Loaded XDNA 2 AIE2P executable (xclbin + XAie transaction stream).
pub const Executable = struct {
    api: *const Api,
    handle: Handle,
    export_ordinal: u32,

    pub fn loadFromBytes(api: *const Api, device: Handle, xclbin: []const u8, txn: []const u8, entry_name: [*:0]const u8) !Executable {
        const xcl_span = ConstByteSpan{ .data = xclbin.ptr, .data_length = xclbin.len };
        const run = AmdxdnaRun{ .transaction = .{ .data = txn.ptr, .data_length = txn.len } };
        const name_len = std.mem.len(entry_name);
        const ep = AmdxdnaEntryPoint{
            .name = .{ .data = entry_name, .size = name_len },
            .runs = &run,
            .run_count = 1,
        };
        const params = AmdxdnaCreateParams{
            .xclbins = &xcl_span,
            .xclbin_count = 1,
            .entry_points = &ep,
            .entry_point_count = 1,
        };
        var exe: Handle = null;
        try api.checkOp("amdxdna_executable_create", api.amdxdna_executable_create(device, &params, &exe));
        errdefer api.executable_release(exe);
        var ord: u32 = 0;
        try api.checkOp("executable_lookup_export_by_name", api.executable_lookup_export_by_name(exe, entry_name, &ord));
        return .{ .api = api, .handle = exe, .export_ordinal = ord };
    }

    pub fn deinit(self: *Executable) void {
        self.api.executable_release(self.handle);
    }
};

/// Multi-entry XDNA 2 executable: ONE shared xclbin/PDI (`pdi_ordinal = 0`) hosting N
/// distinct XAie DMA transaction entry points — ZERO PDI reload between shapes!
pub const MultiExecutable = struct {
    api: *const Api,
    handle: Handle,
    ordinals: [16]u32 = @splat(0),
    count: usize = 0,

    pub const EntrySpec = struct {
        name: [*:0]const u8,
        txn: []const u8,
    };

    pub fn loadSharedPdi(api: *const Api, device: Handle, xclbin: []const u8, specs: []const EntrySpec) !MultiExecutable {
        if (specs.len == 0 or specs.len > 16) return error.InvalidEntryCount;
        const xcl_span = ConstByteSpan{ .data = xclbin.ptr, .data_length = xclbin.len };

        var runs: [16]AmdxdnaRun = undefined;
        var eps: [16]AmdxdnaEntryPoint = undefined;
        for (specs, 0..) |sp, i| {
            runs[i] = .{ .transaction = .{ .data = sp.txn.ptr, .data_length = sp.txn.len } };
            eps[i] = .{
                .name = .{ .data = sp.name, .size = std.mem.len(sp.name) },
                .xclbin_ordinal = 0,
                .pdi_ordinal = 0,
                .runs = &runs[i],
                .run_count = 1,
            };
        }

        const params = AmdxdnaCreateParams{
            .xclbins = &xcl_span,
            .xclbin_count = 1,
            .entry_points = &eps[0],
            .entry_point_count = specs.len,
        };
        var exe: Handle = null;
        try api.checkOp("amdxdna_executable_create", api.amdxdna_executable_create(device, &params, &exe));
        errdefer api.executable_release(exe);

        var res = MultiExecutable{ .api = api, .handle = exe, .count = specs.len };
        for (specs, 0..) |sp, i| {
            try api.checkOp("executable_lookup_export_by_name", api.executable_lookup_export_by_name(exe, sp.name, &res.ordinals[i]));
        }
        return res;
    }

    pub fn deinit(self: *MultiExecutable) void {
        self.api.executable_release(self.handle);
    }

    pub fn entry(self: *const MultiExecutable, idx: usize) Executable {
        return .{ .api = self.api, .handle = self.handle, .export_ordinal = self.ordinals[idx] };
    }
};

/// High-level XDNA 2 runtime context with ERT_CMD_CHAIN batching helpers.
pub const Context = struct {
    api: Api,
    device: Handle,
    stream: Handle,

    pub fn init(dll_path: [*:0]const u8, device_index: c_int) !Context {
        var api = try Api.load(dll_path);
        errdefer api.unload();
        try api.checkOp("gpu_initialize", api.gpu_init(0));
        errdefer _ = api.gpu_shutdown();
        var dev: Handle = null;
        try api.checkOp("gpu_device_get", api.gpu_device_get(device_index, &dev));
        var st: Handle = null;
        try api.checkOp("stream_create", api.stream_create(dev, 0, &st));
        return .{ .api = api, .device = dev, .stream = st };
    }

    pub fn deinit(self: *Context) void {
        if (self.stream != null) {
            self.api.stream_release(self.stream);
            self.stream = null;
        }
        _ = self.api.gpu_shutdown();
        self.api.unload();
    }

    /// Recreate the HRX stream on the existing device to recover from poisoned
    /// command-buffer / semaphore state without reloading model weights.
    pub fn resetStream(self: *Context) !void {
        var new_stream: Handle = null;
        try self.api.checkOp("stream_create(reset)", self.api.stream_create(self.device, 0, &new_stream));
        if (new_stream == null) {
            Api.recordError("stream_create(reset)", "stream_create returned null handle");
            return error.HrxFailed;
        }
        const old_stream = self.stream;
        self.stream = new_stream;
        if (old_stream != null) {
            self.api.stream_release(old_stream);
        }
    }

    pub fn version(self: *const Context) struct { major: c_int, minor: c_int, patch: c_int } {
        var maj: c_int = 0;
        var min: c_int = 0;
        var pat: c_int = 0;
        self.api.runtime_version(&maj, &min, &pat);
        return .{ .major = maj, .minor = min, .patch = pat };
    }

    pub fn deviceCount(self: *const Context) !c_int {
        var n: c_int = 0;
        try self.api.checkOp("gpu_device_count", self.api.gpu_device_count(&n));
        return n;
    }

    pub fn allocBuffer(self: *const Context, size: usize) !Buffer {
        return Buffer.allocPersistent(&self.api, self.stream, size);
    }

    pub fn importHostBuffer(self: *const Context, host_ptr: [*]u8, size: usize) !Buffer {
        return Buffer.importHost(&self.api, self.device, host_ptr, size);
    }

    pub fn loadExecutable(self: *const Context, xclbin: []const u8, txn: []const u8, entry_name: [*:0]const u8) !Executable {
        return Executable.loadFromBytes(&self.api, self.device, xclbin, txn, entry_name);
    }

    pub fn loadMultiExecutable(self: *const Context, xclbin: []const u8, specs: []const MultiExecutable.EntrySpec) !MultiExecutable {
        return MultiExecutable.loadSharedPdi(&self.api, self.device, xclbin, specs);
    }

    /// Record a dispatch into the active stream command buffer (batched into ERT_CMD_CHAIN until synchronize()).
    pub fn recordDispatch(self: *const Context, exe: *const Executable, bindings: []const BufferRef) !void {
        if (self.stream == null) {
            Api.recordError("stream_dispatch", "stream handle is null");
            return error.HrxFailed;
        }
        const cfg = DispatchConfig{};
        try self.api.checkOp("stream_dispatch", self.api.stream_dispatch(
            self.stream,
            exe.handle,
            exe.export_ordinal,
            &cfg,
            null,
            0,
            bindings.ptr,
            bindings.len,
            0,
        ));
    }

    pub fn recordBarrier(self: *const Context) !void {
        if (self.stream == null) {
            Api.recordError("stream_execution_barrier", "stream handle is null");
            return error.HrxFailed;
        }
        try self.api.checkOp("stream_execution_barrier", self.api.stream_execution_barrier(self.stream));
    }

    pub fn flush(self: *const Context) !void {
        if (self.stream == null) {
            Api.recordError("stream_flush", "stream handle is null");
            return error.HrxFailed;
        }
        try self.api.checkOp("stream_flush", self.api.stream_flush(self.stream));
    }

    pub fn synchronize(self: *const Context) !void {
        if (self.stream == null) {
            Api.recordError("stream_synchronize", "stream handle is null");
            return error.HrxFailed;
        }
        try self.api.checkOp("stream_synchronize", self.api.stream_synchronize(self.stream));
    }
};

pub fn recordError(op: []const u8, msg: []const u8) void {
    Api.recordError(op, msg);
}

pub fn lastError(out_buf: []u8) []const u8 {
    return Api.lastError(out_buf);
}

pub fn lastErrorSeq() u64 {
    return Api.lastErrorSeq();
}

pub fn clearLastError() void {
    Api.clearLastError();
}

/// Read an environment variable into `buf`, returning the non-empty slice or `null`.
pub fn getEnv(name: [*:0]const u8, buf: []u8) ?[]const u8 {
    if (comptime !is_supported) return null;
    if (buf.len == 0) return null;
    const cap: win.DWORD = @intCast(@min(buf.len, std.math.maxInt(win.DWORD)));
    const n = win.GetEnvironmentVariableA(name, buf.ptr, cap);
    if (n == 0 or n >= buf.len) return null;
    return buf[0..n];
}

/// Read `primary` env var first, falling back to `legacy` if unset or empty.
/// If `primary` is set (non-empty) but exceeds `buf`, returns `null` without falling back to `legacy`.
pub fn getEnvDual(primary: [*:0]const u8, legacy: [*:0]const u8, buf: []u8) ?[]const u8 {
    if (comptime !is_supported) return null;
    if (buf.len == 0) return null;
    const cap: win.DWORD = @intCast(@min(buf.len, std.math.maxInt(win.DWORD)));
    const pn = win.GetEnvironmentVariableA(primary, buf.ptr, cap);
    if (pn > 0) {
        return if (pn < buf.len) buf[0..pn] else null;
    }
    return getEnv(legacy, buf);
}

/// Block the calling thread until `*addr != expected` (spurious wakeups possible; caller must loop).
/// Zero external DLLs: uses `ntdll.RtlWaitOnAddress` on Windows and `FUTEX_WAIT_PRIVATE` on Linux.
pub fn futexWait(addr: *const std.atomic.Value(u32), expected: u32) void {
    if (comptime is_windows) {
        var exp = expected;
        _ = std.os.windows.ntdll.RtlWaitOnAddress(&addr.raw, &exp, @sizeOf(u32), null);
    } else if (comptime is_linux) {
        const rc = std.os.linux.futex_4arg(&addr.raw, .{ .cmd = .WAIT, .private = true }, expected, null);
        switch (std.os.linux.errno(rc)) {
            .SUCCESS, .INTR, .AGAIN => {},
            else => {},
        }
    } else {
        std.atomic.spinLoopHint();
    }
}

/// Wake all threads parked in `futexWait(addr, ...)`.
pub fn futexWakeAll(addr: *const std.atomic.Value(u32)) void {
    if (comptime is_windows) {
        std.os.windows.ntdll.RtlWakeAddressAll(&addr.raw);
    } else if (comptime is_linux) {
        _ = std.os.linux.futex_3arg(&addr.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
    }
}

/// Wake a single thread parked in `futexWait(addr, ...)`.
pub fn futexWakeOne(addr: *const std.atomic.Value(u32)) void {
    if (comptime is_windows) {
        std.os.windows.ntdll.RtlWakeAddressSingle(&addr.raw);
    } else if (comptime is_linux) {
        _ = std.os.linux.futex_3arg(&addr.raw, .{ .cmd = .WAKE, .private = true }, 1);
    }
}

/// Read an env var, automatically checking `TRIHELIX_<suffix>` before `ZIG_XDNA_<suffix>` whether `name` starts with `TRIHELIX_` or `ZIG_XDNA_`.
pub fn getEnvCompat(name: [*:0]const u8, buf: []u8) ?[]const u8 {
    if (comptime !is_supported) return null;
    if (buf.len == 0) return null;
    const ns = std.mem.span(name);
    const suffix: ?[]const u8 = if (std.mem.startsWith(u8, ns, "TRIHELIX_"))
        ns["TRIHELIX_".len..]
    else if (std.mem.startsWith(u8, ns, "ZIG_XDNA_"))
        ns["ZIG_XDNA_".len..]
    else
        null;
    if (suffix) |sfx| {
        var pbuf: [256]u8 = @splat(0);
        var lbuf: [256]u8 = @splat(0);
        if ("TRIHELIX_".len + sfx.len < pbuf.len and "ZIG_XDNA_".len + sfx.len < lbuf.len) {
            @memcpy(pbuf[0.."TRIHELIX_".len], "TRIHELIX_");
            @memcpy(pbuf["TRIHELIX_".len..][0..sfx.len], sfx);
            @memcpy(lbuf[0.."ZIG_XDNA_".len], "ZIG_XDNA_");
            @memcpy(lbuf["ZIG_XDNA_".len..][0..sfx.len], sfx);
            return getEnvDual(@ptrCast(&pbuf), @ptrCast(&lbuf), buf);
        }
    }
    return getEnv(name, buf);
}

test "HRX C ABI struct sizes match x86_64 hrx_runtime.h / hrx_amdxdna.h" {
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(DispatchConfig));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(BufferParams));
    if (@sizeOf(usize) == 8) {
        try std.testing.expectEqual(@as(usize, 24), @sizeOf(BufferRef));
        try std.testing.expectEqual(@as(usize, 16), @sizeOf(ConstByteSpan));
        try std.testing.expectEqual(@as(usize, 16), @sizeOf(StringView));
        try std.testing.expectEqual(@as(usize, 40), @sizeOf(AmdxdnaRun));
        try std.testing.expectEqual(@as(usize, 72), @sizeOf(AmdxdnaEntryPoint));
        try std.testing.expectEqual(@as(usize, 48), @sizeOf(AmdxdnaCreateParams));
    }
}

test "OS event, timer, and virtual memory primitives work on Windows and Linux" {
    if (comptime !is_supported) return;
    var freq: i64 = 0;
    try std.testing.expect(win.QueryPerformanceFrequency(&freq) != 0);
    try std.testing.expect(freq > 0);
    var t0: i64 = 0;
    try std.testing.expect(win.QueryPerformanceCounter(&t0) != 0);

    const ev = win.CreateEventA(null, 1, 0, null) orelse return error.OutOfMemory;
    defer _ = win.CloseHandle(ev);
    try std.testing.expectEqual(@as(win.DWORD, 258), win.WaitForSingleObject(ev, 0));
    try std.testing.expect(win.SetEvent(ev) != 0);
    try std.testing.expectEqual(@as(win.DWORD, 0), win.WaitForSingleObject(ev, 0));
    try std.testing.expect(win.ResetEvent(ev) != 0);
    try std.testing.expectEqual(@as(win.DWORD, 258), win.WaitForSingleObject(ev, 0));

    const mem = win.VirtualAlloc(null, 4096, win.MEM_COMMIT | win.MEM_RESERVE, win.PAGE_READWRITE) orelse return error.OutOfMemory;
    const bytes: [*]u8 = @ptrCast(mem);
    bytes[0] = 0x5A;
    bytes[4095] = 0xA5;
    try std.testing.expectEqual(@as(u8, 0x5A), bytes[0]);
    try std.testing.expectEqual(@as(u8, 0xA5), bytes[4095]);
    try std.testing.expect(win.VirtualFree(mem, 0, win.MEM_RELEASE) != 0);

    // Verify >512 concurrent VirtualAlloc/VirtualFree mappings grow dynamically without dropping tracking.
    var allocs: [600]*anyopaque = undefined;
    var n_alloc: usize = 0;
    errdefer for (allocs[0..n_alloc]) |p| {
        _ = win.VirtualFree(p, 0, win.MEM_RELEASE);
    };
    while (n_alloc < allocs.len) : (n_alloc += 1) {
        const p = win.VirtualAlloc(null, 4096, win.MEM_COMMIT | win.MEM_RESERVE, win.PAGE_READWRITE) orelse return error.OutOfMemory;
        const pb: [*]u8 = @ptrCast(p);
        pb[0] = @intCast(n_alloc & 0xff);
        allocs[n_alloc] = p;
    }
    for (allocs[0..n_alloc], 0..) |p, idx| {
        const pb: [*]const u8 = @ptrCast(p);
        try std.testing.expectEqual(@as(u8, @intCast(idx & 0xff)), pb[0]);
        try std.testing.expect(win.VirtualFree(p, 0, win.MEM_RELEASE) != 0);
    }
    n_alloc = 0;
}

fn testSetEnv(name: [*:0]const u8, val: ?[*:0]const u8) void {
    if (comptime is_windows) {
        const k32 = struct {
            extern "kernel32" fn SetEnvironmentVariableA(lpName: [*:0]const u8, lpValue: ?[*:0]const u8) callconv(.winapi) win.BOOL;
        };
        _ = k32.SetEnvironmentVariableA(name, val);
    } else if (comptime is_linux) {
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

test "getEnvCompat checks TRIHELIX_* first and falls back to ZIG_XDNA_* for both prefixes" {
    if (comptime !is_supported) return;
    const tri_var: [*:0]const u8 = "TRIHELIX_M1_TEST_COMPAT";
    const zig_var: [*:0]const u8 = "ZIG_XDNA_M1_TEST_COMPAT";
    defer testSetEnv(tri_var, null);
    defer testSetEnv(zig_var, null);

    var buf: [64]u8 = undefined;

    // 1. Both unset -> null for both query prefixes
    testSetEnv(tri_var, null);
    testSetEnv(zig_var, null);
    try std.testing.expect(getEnvCompat(tri_var, &buf) == null);
    try std.testing.expect(getEnvCompat(zig_var, &buf) == null);

    // 2. Only ZIG_XDNA_* set -> both TRIHELIX_* and ZIG_XDNA_* callers get it
    testSetEnv(zig_var, "legacy_val");
    try std.testing.expectEqualStrings("legacy_val", getEnvCompat(tri_var, &buf).?);
    try std.testing.expectEqualStrings("legacy_val", getEnvCompat(zig_var, &buf).?);

    // 3. Both set -> TRIHELIX_* takes precedence regardless of caller prefix
    testSetEnv(tri_var, "primary_val");
    try std.testing.expectEqualStrings("primary_val", getEnvCompat(tri_var, &buf).?);
    try std.testing.expectEqualStrings("primary_val", getEnvCompat(zig_var, &buf).?);

    // 4. Exact (buf.len - 1)-char capacity and overflow bounds
    var buf2: [2]u8 = undefined;
    testSetEnv(tri_var, "1");
    try std.testing.expectEqualStrings("1", getEnv(tri_var, &buf2).?);
    try std.testing.expectEqualStrings("1", getEnvCompat(tri_var, &buf2).?);
    try std.testing.expectEqualStrings("1", getEnvCompat(zig_var, &buf2).?);

    var buf1: [1]u8 = undefined;
    try std.testing.expect(getEnv(tri_var, &buf1) == null);
    var buf0: [0]u8 = undefined;
    try std.testing.expect(getEnv(tri_var, &buf0) == null);

    var buf10: [10]u8 = undefined;
    testSetEnv(tri_var, "123456789");
    try std.testing.expectEqualStrings("123456789", getEnv(tri_var, &buf10).?);
    try std.testing.expectEqualStrings("123456789", getEnvCompat(tri_var, &buf10).?);
    try std.testing.expectEqualStrings("123456789", getEnvCompat(zig_var, &buf10).?);

    // 5. Oversized TRIHELIX_* MUST NOT fall back to shorter ZIG_XDNA_*
    testSetEnv(tri_var, "1234567890"); // 10 chars -> does not fit in [10]u8 or [4]u8
    testSetEnv(zig_var, "ok"); // short legacy value
    try std.testing.expect(getEnvCompat(tri_var, &buf10) == null);
    try std.testing.expect(getEnvCompat(zig_var, &buf10) == null);
    var buf4: [4]u8 = undefined;
    try std.testing.expect(getEnvCompat(tri_var, &buf4) == null);
    try std.testing.expect(getEnvCompat(zig_var, &buf4) == null);
}

test "futexWait, futexWakeOne, and futexWakeAll wake parked threads cleanly" {
    if (comptime !is_supported) return;
    const State = struct {
        val: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        woken: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        fn waiter(st: *@This(), target: u32) void {
            while (st.val.load(.acquire) < target) {
                futexWait(&st.val, 0);
            }
            _ = st.woken.fetchAdd(1, .seq_cst);
        }
    };
    var st = State{};
    const t0 = try std.Thread.spawn(.{}, State.waiter, .{ &st, 1 });
    const t1 = try std.Thread.spawn(.{}, State.waiter, .{ &st, 1 });
    const t2 = try std.Thread.spawn(.{}, State.waiter, .{ &st, 1 });
    win.Sleep(5);
    st.val.store(1, .seq_cst);
    futexWakeOne(&st.val);
    futexWakeAll(&st.val);
    t0.join();
    t1.join();
    t2.join();
    try std.testing.expectEqual(@as(u32, 3), st.woken.load(.seq_cst));
}

test "Api.checkOp formats and records HRX status messages and frees status cleanly" {
    const Mock = struct {
        var to_str_calls: usize = 0;
        var free_msg_calls: usize = 0;
        var ignore_calls: usize = 0;
        var fail_to_str: bool = false;
        var msg_buf = "ERT_CMD_CHAIN did not complete: ert state 4\x00".*;

        fn statusToString(_: Status, out_msg: *?[*:0]u8, out_len: *usize) callconv(.c) Status {
            to_str_calls += 1;
            if (fail_to_str) {
                out_msg.* = null;
                out_len.* = 0;
                return @ptrFromInt(0x200);
            }
            const s: [*:0]u8 = @ptrCast(&msg_buf);
            out_msg.* = s;
            out_len.* = std.mem.len(s);
            return null;
        }
        fn statusFreeMsg(_: ?[*:0]u8) callconv(.c) void {
            free_msg_calls += 1;
        }
        fn statusIgnore(_: Status) callconv(.c) void {
            ignore_calls += 1;
        }
    };

    Api.g_suppress_stderr_log.store(1, .release);
    defer Api.g_suppress_stderr_log.store(0, .release);
    clearLastError();
    defer clearLastError();

    var api: Api = undefined;
    api.status_to_string = Mock.statusToString;
    api.status_free_message = Mock.statusFreeMsg;
    api.status_ignore = Mock.statusIgnore;

    // 1. Null status is OK
    try api.checkOp("noop", null);

    // 2. Non-null status formats, records, frees message, and ignores status
    Mock.fail_to_str = false;
    try std.testing.expectError(error.HrxFailed, api.checkOp("stream_synchronize", @ptrFromInt(0x100)));
    try std.testing.expectEqual(@as(usize, 1), Mock.to_str_calls);
    try std.testing.expectEqual(@as(usize, 1), Mock.free_msg_calls);
    try std.testing.expectEqual(@as(usize, 1), Mock.ignore_calls);

    var eb: [256]u8 = undefined;
    try std.testing.expectEqualStrings("stream_synchronize: ERT_CMD_CHAIN did not complete: ert state 4", lastError(&eb));

    // 3. Fallback when status_to_string itself returns an error status (both statuses ignored)
    Mock.fail_to_str = true;
    try std.testing.expectError(error.HrxFailed, api.check(@ptrFromInt(0x101)));
    try std.testing.expectEqual(@as(usize, 2), Mock.to_str_calls);
    try std.testing.expectEqual(@as(usize, 1), Mock.free_msg_calls);
    try std.testing.expectEqual(@as(usize, 3), Mock.ignore_calls);
    try std.testing.expectEqualStrings("hrx: HRX error (no message)", lastError(&eb));
}

test "Context.resetStream swaps stream on success and preserves old stream on failure" {
    const Mock = struct {
        var create_calls: usize = 0;
        var release_calls: usize = 0;
        var released_handle: Handle = null;
        var fail_create: bool = false;
        var err_msg = "device reset in progress\x00".*;

        fn streamCreate(_: Handle, _: u32, out_st: *Handle) callconv(.c) Status {
            create_calls += 1;
            if (fail_create) return @ptrFromInt(0x300);
            out_st.* = @ptrFromInt(0xBEEF);
            return null;
        }
        fn streamRelease(st: Handle) callconv(.c) void {
            release_calls += 1;
            released_handle = st;
        }
        fn statusToString(_: Status, out_msg: *?[*:0]u8, out_len: *usize) callconv(.c) Status {
            const s: [*:0]u8 = @ptrCast(&err_msg);
            out_msg.* = s;
            out_len.* = std.mem.len(s);
            return null;
        }
        fn statusFreeMsg(_: ?[*:0]u8) callconv(.c) void {}
        fn statusIgnore(_: Status) callconv(.c) void {}
    };

    Api.g_suppress_stderr_log.store(1, .release);
    defer Api.g_suppress_stderr_log.store(0, .release);
    clearLastError();
    defer clearLastError();

    var api: Api = undefined;
    api.stream_create = Mock.streamCreate;
    api.stream_release = Mock.streamRelease;
    api.status_to_string = Mock.statusToString;
    api.status_free_message = Mock.statusFreeMsg;
    api.status_ignore = Mock.statusIgnore;

    var ctx = Context{
        .api = api,
        .device = @ptrFromInt(0xDEAD),
        .stream = @ptrFromInt(0xCAFE),
    };

    // 1. Failure preserves device and old stream and records error
    Mock.fail_create = true;
    try std.testing.expectError(error.HrxFailed, ctx.resetStream());
    try std.testing.expectEqual(@as(?*anyopaque, @ptrFromInt(0xDEAD)), ctx.device);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrFromInt(0xCAFE)), ctx.stream);
    try std.testing.expectEqual(@as(usize, 0), Mock.release_calls);

    // 2. Success swaps to new stream, preserves device, and releases old stream
    Mock.fail_create = false;
    try ctx.resetStream();
    try std.testing.expectEqual(@as(?*anyopaque, @ptrFromInt(0xDEAD)), ctx.device);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrFromInt(0xBEEF)), ctx.stream);
    try std.testing.expectEqual(@as(usize, 1), Mock.release_calls);
    try std.testing.expectEqual(@as(?*anyopaque, @ptrFromInt(0xCAFE)), Mock.released_handle);
}
