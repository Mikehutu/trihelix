//! Persistent NVMe Prefix/Session Cache (`THKV1`) inspired by HorizonKV (`ashhart/HKV`, MIT).
//!
//! Stores verified recurrent-state + KV-cache prefix checkpoints to disk so coding sessions
//! resume in milliseconds across server restarts and model swaps instead of re-prefilling
//! 16K–256K prompts from scratch.
//!
//! Safety guarantees:
//!   - Atomic writes (`<key>.thkv.tmp` -> rename to `<key>.thkv`) prevent torn files on crash.
//!   - Strict header validation (`THKV1` magic, version, `arch_hash`, `kv_mode`, exact sizes)
//!     plus FNV-1a 64-bit checksum over tokens + recurrent state + KV payload.
//!   - Prefix discovery reads ONLY the fixed header + token IDs of candidate files, skipping
//!     non-matching checkpoints with zero state/KV disk I/O.

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");

pub const MAGIC = [8]u8{ 'T', 'H', 'K', 'V', '1', 0, 0, 0 };
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 64;
pub const DEFAULT_MAX_SESSION_BYTES: u64 = 20 * 1024 * 1024 * 1024; // 20 GiB default cap

pub fn resolveMaxSessionBytes() u64 {
    var buf: [32]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_SESSION_MAX_GB", &buf)) |val| {
        const gb = std.fmt.parseInt(u64, std.mem.trim(u8, val, " \t\r\n"), 10) catch return DEFAULT_MAX_SESSION_BYTES;
        if (gb == 0) return 0; // 0 disables cap
        return std.math.mul(u64, gb, 1024 * 1024 * 1024) catch std.math.maxInt(u64);
    }
    return DEFAULT_MAX_SESSION_BYTES;
}

const SessionFileEntry = struct {
    name: []u8,
    size: u64,
    mtime_ns: i128,

    fn olderFirst(_: void, a: SessionFileEntry, b: SessionFileEntry) bool {
        if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
        return std.mem.lessThan(u8, a.name, b.name);
    }
};

/// Prune oldest `.thkv` files in `dir_path` (and stale `.thkv.tmp` leftovers) so `total + incoming_bytes <= max_bytes`.
/// No-op when `max_bytes == 0`.
pub fn pruneDirToBudget(
    a: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    max_bytes: u64,
    incoming_bytes: u64,
) void {
    if (max_bytes == 0 or dir_path.len == 0) return;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return;
    defer dir.close(io);

    var entries: std.ArrayList(SessionFileEntry) = .empty;
    defer {
        for (entries.items) |e| a.free(e.name);
        entries.deinit(a);
    }

    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .file) continue;
        if (std.mem.endsWith(u8, entry.name, ".thkv.tmp")) {
            dir.deleteFile(io, entry.name) catch {};
            continue;
        }
        if (!std.mem.endsWith(u8, entry.name, ".thkv")) continue;
        const st = dir.statFile(io, entry.name, .{}) catch continue;
        const dup = a.dupe(u8, entry.name) catch continue;
        entries.append(a, .{
            .name = dup,
            .size = st.size,
            .mtime_ns = st.mtime.nanoseconds,
        }) catch {
            a.free(dup);
            continue;
        };
        total +|= st.size;
    }

    if (total +| incoming_bytes <= max_bytes) return;
    std.mem.sort(SessionFileEntry, entries.items, {}, SessionFileEntry.olderFirst);
    for (entries.items) |e| {
        if (total +| incoming_bytes <= max_bytes) break;
        dir.deleteFile(io, e.name) catch {};
        total -|= e.size;
    }
}

pub const SessionHeader = extern struct {
    magic: [8]u8 = MAGIC,
    version: u32 = VERSION,
    kv_mode: u32 = 0,
    token_count: u32 = 0,
    reserved: u32 = 0,
    arch_hash: u64 = 0,
    tokens_hash: u64 = 0,
    state_bytes: u64 = 0,
    kv_bytes: u64 = 0,
    payload_fnv1a: u64 = 0,
};

comptime {
    if (@sizeOf(SessionHeader) != HEADER_SIZE) @compileError("SessionHeader must be 64 bytes");
}

pub const LoadedSession = struct {
    tokens: []u32,
    state: []u8,
    kv: []u8,

    pub fn deinit(self: *LoadedSession, a: std.mem.Allocator) void {
        a.free(self.tokens);
        a.free(self.state);
        a.free(self.kv);
    }
};

pub fn fnv1a64(bytes: []const u8) u64 {
    return fnv1a64Update(0xcbf29ce484222325, bytes);
}

pub fn fnv1a64Update(seed: u64, bytes: []const u8) u64 {
    var h: u64 = seed;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

pub fn hashArchTag(tag: []const u8) u64 {
    return fnv1a64(tag);
}

pub fn hashTokens(tokens: []const u32) u64 {
    return fnv1a64(std.mem.sliceAsBytes(tokens));
}

fn computePayloadHash(tokens: []const u32, state: []const u8, kv: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    h = fnv1a64Update(h, std.mem.sliceAsBytes(tokens));
    h = fnv1a64Update(h, state);
    h = fnv1a64Update(h, kv);
    return h;
}

/// Atomically persist one prefix checkpoint (`tokens`, `state`, `kv`) under `dir_path`.
/// File name is `<arch_hex16>_<tok_hex16>_<len>.thkv`.
pub fn saveSession(
    a: std.mem.Allocator,
    dir_path: []const u8,
    arch_hash: u64,
    kv_mode: u32,
    tokens: []const u32,
    state: []const u8,
    kv: []const u8,
) !void {
    if (dir_path.len == 0 or tokens.len == 0) return error.InvalidArgs;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    const incoming_bytes: u64 = HEADER_SIZE + @as(u64, tokens.len) * @sizeOf(u32) + state.len + kv.len;
    pruneDirToBudget(a, io, dir_path, resolveMaxSessionBytes(), incoming_bytes);

    const thash = hashTokens(tokens);
    const fname = try std.fmt.allocPrint(a, "{x:0>16}_{x:0>16}_{d}.thkv", .{ arch_hash, thash, tokens.len });
    defer a.free(fname);
    const tmp_name = try std.fmt.allocPrint(a, "{s}.tmp", .{fname});
    defer a.free(tmp_name);

    const dest_path = try std.fs.path.join(a, &.{ dir_path, fname });
    defer a.free(dest_path);
    const tmp_path = try std.fs.path.join(a, &.{ dir_path, tmp_name });
    defer a.free(tmp_path);

    const hdr = SessionHeader{
        .kv_mode = kv_mode,
        .token_count = @intCast(tokens.len),
        .arch_hash = arch_hash,
        .tokens_hash = thash,
        .state_bytes = state.len,
        .kv_bytes = kv.len,
        .payload_fnv1a = computePayloadHash(tokens, state, kv),
    };

    var file = try std.Io.Dir.cwd().createFile(io, tmp_path, .{
        .read = false,
        .truncate = true,
        .permissions = if (comptime builtin.os.tag == .windows) .default_file else .fromMode(0o600),
    });
    var closed = false;
    errdefer {
        if (!closed) file.close(io);
        std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    }

    var off: u64 = 0;
    const hdr_bytes = std.mem.asBytes(&hdr);
    try file.writePositionalAll(io, hdr_bytes, off);
    off += hdr_bytes.len;
    const tok_bytes = std.mem.sliceAsBytes(tokens);
    try file.writePositionalAll(io, tok_bytes, off);
    off += tok_bytes.len;
    if (state.len > 0) {
        try file.writePositionalAll(io, state, off);
        off += state.len;
    }
    if (kv.len > 0) {
        try file.writePositionalAll(io, kv, off);
        off += kv.len;
    }
    file.close(io);
    closed = true;

    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), dest_path, io);
}

/// Load and FNV-1a verify one `.thkv` session file.
pub fn loadSessionFile(
    a: std.mem.Allocator,
    file_path: []const u8,
    expected_arch_hash: u64,
    expected_kv_mode: u32,
) !LoadedSession {
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var file = try std.Io.Dir.cwd().openFile(io, file_path, .{ .allow_directory = false });
    defer file.close(io);

    const st = try file.stat(io);
    if (st.size < HEADER_SIZE) return error.CorruptSession;

    var hdr_buf: [HEADER_SIZE]u8 = undefined;
    if ((try file.readPositionalAll(io, &hdr_buf, 0)) != HEADER_SIZE) return error.CorruptSession;
    const hdr = std.mem.bytesToValue(SessionHeader, &hdr_buf);

    if (!std.mem.eql(u8, &hdr.magic, &MAGIC) or hdr.version != VERSION) return error.InvalidSessionVersion;
    if (hdr.arch_hash != expected_arch_hash) return error.ArchMismatch;
    if (hdr.kv_mode != expected_kv_mode) return error.KvModeMismatch;
    if (hdr.token_count == 0) return error.CorruptSession;

    const tok_len: usize = @intCast(hdr.token_count);
    const tok_bytes_len: u64 = @as(u64, tok_len) * @sizeOf(u32);
    const expected_size: u64 = HEADER_SIZE + tok_bytes_len + hdr.state_bytes + hdr.kv_bytes;
    if (st.size != expected_size) return error.CorruptSession;

    const tokens = try a.alloc(u32, tok_len);
    errdefer a.free(tokens);
    const state = try a.alloc(u8, @intCast(hdr.state_bytes));
    errdefer a.free(state);
    const kv = try a.alloc(u8, @intCast(hdr.kv_bytes));
    errdefer a.free(kv);

    var off: u64 = HEADER_SIZE;
    if ((try file.readPositionalAll(io, std.mem.sliceAsBytes(tokens), off)) != tok_bytes_len) return error.CorruptSession;
    off += tok_bytes_len;
    if (state.len > 0) {
        if ((try file.readPositionalAll(io, state, off)) != state.len) return error.CorruptSession;
        off += state.len;
    }
    if (kv.len > 0) {
        if ((try file.readPositionalAll(io, kv, off)) != kv.len) return error.CorruptSession;
    }

    if (hashTokens(tokens) != hdr.tokens_hash) return error.ChecksumMismatch;
    if (computePayloadHash(tokens, state, kv) != hdr.payload_fnv1a) return error.ChecksumMismatch;

    return .{ .tokens = tokens, .state = state, .kv = kv };
}

/// Scan `dir_path` headers only and load the longest strict prefix session (`ckpt.len < query_tokens.len`)
/// matching `arch_hash`, `kv_mode`, and `min_tokens`. Returns `null` on miss or error.
pub fn findAndLoadBestPrefix(
    a: std.mem.Allocator,
    dir_path: []const u8,
    arch_hash: u64,
    kv_mode: u32,
    query_tokens: []const u32,
    min_tokens: usize,
) ?LoadedSession {
    if (dir_path.len == 0 or query_tokens.len <= 1) return null;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var attempts: usize = 0;
    while (attempts < 4) : (attempts += 1) {
        var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return null;
        defer dir.close(io);

        var best_name: ?[]u8 = null;
        defer if (best_name) |bn| a.free(bn);
        var best_len: usize = min_tokens;

        var it = dir.iterate();
        while (it.next(io) catch null) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.name, ".thkv")) continue;

            var f = dir.openFile(io, entry.name, .{ .allow_directory = false }) catch continue;
            var hdr_buf: [HEADER_SIZE]u8 = undefined;
            const n_hdr = f.readPositionalAll(io, &hdr_buf, 0) catch 0;
            if (n_hdr != HEADER_SIZE) {
                f.close(io);
                dir.deleteFile(io, entry.name) catch {};
                continue;
            }
            const hdr = std.mem.bytesToValue(SessionHeader, &hdr_buf);
            if (!std.mem.eql(u8, &hdr.magic, &MAGIC) or hdr.version != VERSION) {
                f.close(io);
                dir.deleteFile(io, entry.name) catch {};
                continue;
            }
            if (hdr.arch_hash != arch_hash or hdr.kv_mode != kv_mode) {
                f.close(io);
                continue;
            }

            const n_tok: usize = @intCast(hdr.token_count);
            // Must be a strict prefix (leave >= 1 token for fresh logits) and beat current best.
            if (n_tok <= best_len or n_tok >= query_tokens.len) {
                f.close(io);
                continue;
            }

            // Fast hash check before reading token IDs from disk!
            if (hashTokens(query_tokens[0..n_tok]) != hdr.tokens_hash) {
                f.close(io);
                continue;
            }

            // Confirm exact token equality on hash hit.
            const tok_buf = a.alloc(u32, n_tok) catch {
                f.close(io);
                continue;
            };
            defer a.free(tok_buf);
            const want_bytes = n_tok * @sizeOf(u32);
            const got_toks = f.readPositionalAll(io, std.mem.sliceAsBytes(tok_buf), HEADER_SIZE) catch 0;
            f.close(io);
            if (got_toks != want_bytes or !std.mem.eql(u32, tok_buf, query_tokens[0..n_tok])) continue;

            if (best_name) |old| a.free(old);
            best_name = a.dupe(u8, entry.name) catch null;
            if (best_name != null) best_len = n_tok;
        }

        const winner = best_name orelse return null;
        const full_path = std.fs.path.join(a, &.{ dir_path, winner }) catch return null;
        defer a.free(full_path);

        if (loadSessionFile(a, full_path, arch_hash, kv_mode)) |sess| {
            return sess;
        } else |err| switch (err) {
            error.CorruptSession, error.ChecksumMismatch, error.InvalidSessionVersion => {
                // Self-heal: remove damaged checkpoint and retry for next-longest intact prefix!
                dir.deleteFile(io, winner) catch {};
                continue;
            },
            else => return null,
        }
    }
    return null;
}

// =============================================================================
// Unit Tests
// =============================================================================

test "kv_session save/load round-trip, longest prefix selection, and corruption rejection" {
    const a = std.testing.allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const arch = hashArchTag("nemotron_h_cascade3:v1");
    const t_short = [_]u32{ 10, 20, 30, 40 };
    const t_long = [_]u32{ 10, 20, 30, 40, 50, 60, 70 };
    const t_query = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90 };

    const st_short = "mamba_state_short";
    const kv_short = "kv_payload_short";
    const st_long = "mamba_state_long_exact_bytes";
    const kv_long = "kv_payload_long_q8_32_blocks";

    try saveSession(a, tmp_abs, arch, 1, &t_short, st_short, kv_short);
    try saveSession(a, tmp_abs, arch, 1, &t_long, st_long, kv_long);

    // 1. Must pick the longest strict prefix (7 tokens > 4 tokens).
    var loaded = findAndLoadBestPrefix(a, tmp_abs, arch, 1, &t_query, 0) orelse return error.ExpectedSessionHit;
    defer loaded.deinit(a);
    try std.testing.expectEqualSlices(u32, &t_long, loaded.tokens);
    try std.testing.expectEqualStrings(st_long, loaded.state);
    try std.testing.expectEqualStrings(kv_long, loaded.kv);

    // 2. Wrong kv_mode or arch_hash must miss cleanly.
    try std.testing.expect(findAndLoadBestPrefix(a, tmp_abs, arch, 0, &t_query, 0) == null);
    try std.testing.expect(findAndLoadBestPrefix(a, tmp_abs, hashArchTag("other"), 1, &t_query, 0) == null);

    // 3. Flipping one payload byte must be rejected by FNV-1a checksum.
    const thash = hashTokens(&t_long);
    const fname = try std.fmt.allocPrint(a, "{x:0>16}_{x:0>16}_{d}.thkv", .{ arch, thash, t_long.len });
    defer a.free(fname);
    const full = try std.fs.path.join(a, &.{ tmp_abs, fname });
    defer a.free(full);

    {
        var f = try std.Io.Dir.cwd().openFile(io, full, .{ .mode = .read_write, .allow_directory = false });
        defer f.close(io);
        var b: [1]u8 = undefined;
        const pos = HEADER_SIZE + t_long.len * @sizeOf(u32);
        _ = try f.readPositionalAll(io, &b, pos);
        b[0] ^= 0xFF;
        try f.writePositionalAll(io, &b, pos);
    }
    try std.testing.expectError(error.ChecksumMismatch, loadSessionFile(a, full, arch, 1));

    // 4. Self-healing: findAndLoadBestPrefix must delete the corrupted long file and fall back to t_short!
    var fallback = findAndLoadBestPrefix(a, tmp_abs, arch, 1, &t_query, 0) orelse return error.ExpectedFallbackHit;
    defer fallback.deinit(a);
    try std.testing.expectEqualSlices(u32, &t_short, fallback.tokens);
    try std.testing.expectEqualStrings(st_short, fallback.state);

    // 5. LRU budget pruning must evict files to fit max_bytes.
    const t_a = [_]u32{ 1, 2, 3, 4 };
    const t_b = [_]u32{ 5, 6, 7, 8 };
    try saveSession(a, tmp_abs, arch, 1, &t_a, "aaaaaaaaaa", "bbbbbbbbbb");
    try saveSession(a, tmp_abs, arch, 1, &t_b, "cccccccccc", "dddddddddd");
    // Prune down to 120 bytes (room for at most 1 tiny ~100B session file).
    pruneDirToBudget(a, io, tmp_abs, 120, 0);
    var dir_chk = try std.Io.Dir.cwd().openDir(io, tmp_abs, .{ .iterate = true });
    defer dir_chk.close(io);
    var remain: usize = 0;
    var it_chk = dir_chk.iterate();
    while (try it_chk.next(io)) |e| {
        if (e.kind == .file and std.mem.endsWith(u8, e.name, ".thkv")) remain += 1;
    }
    try std.testing.expect(remain <= 1);
    _ = builtin.os.tag;
}
