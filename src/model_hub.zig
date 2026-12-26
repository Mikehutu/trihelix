//! `model_hub` — Shared Model Catalog, Workspace Scanner, `.xdna` Inspector & Resumable HF/HTTP Downloader.
//!
//! Used by `trihelix web`, `trihelix tui`, and CLI subcommands (`pull`, `models`, `info`).
//! Zero external runtime dependencies — pure Zig 0.17.0 stdlib (`std.http.Client`, `std.Io`, `std.crypto.hash.sha2`).

const std = @import("std");
const builtin = @import("builtin");
const hrx = @import("hrx.zig");
const xfmt = @import("xdna_format.zig");

pub const KernelKind = enum {
    none,
    b4,
    b16,

    pub fn label(self: KernelKind) []const u8 {
        return switch (self) {
            .none => "none",
            .b4 => "univ_b4",
            .b16 => "univ_b16",
        };
    }
};

pub const CatalogEntry = struct {
    id: []const u8,
    name: []const u8,
    family: []const u8,
    prebuilt_repo: ?[]const u8 = null,
    prebuilt_url: ?[]const u8 = null,
    bf16_repo: ?[]const u8 = null,
    recipe_repo: ?[]const u8 = null,
    serve_cmd: []const u8,
    needs_kernels: KernelKind,
    default_port: u16,
    supports_npu: bool,
    supports_cpu: bool,
    notes: []const u8,
};

pub const OFFICIAL_CATALOG = [_]CatalogEntry{
    .{
        .id = "qwen4-35b-a3b",
        .name = "Qwen4-35B-A3B",
        .family = "Qwen4 MoE + DFlash2 + Engram",
        .prebuilt_repo = "hutubros-lab/Qwen4-35B-A3B-XDNA2",
        .recipe_repo = null,
        .serve_cmd = "serve",
        .needs_kernels = .b4,
        .default_port = 8080,
        .supports_npu = true,
        .supports_cpu = false,
        .notes = "MoE chat & coding on XDNA 2 NPU (requires univ_b4 kernels; optional Engram GGUF).",
    },
    .{
        .id = "nemotron-cascade-3-30b-a3b",
        .name = "Nemotron-Cascade-3-30B-A3B",
        .family = "Hybrid Mamba-2 + MoE + NoPE GQA",
        .prebuilt_repo = null,
        .prebuilt_url = null,
        .bf16_repo = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        .recipe_repo = null,
        .serve_cmd = "serve-cascade3",
        .needs_kernels = .none,
        .default_port = 8085,
        .supports_npu = true,
        .supports_cpu = true,
        .notes = "Hybrid Mamba-2 + MoE runtime; CPU/Vulkan or optional NPU.",
    },
    .{
        .id = "inkling-2-mini",
        .name = "Inkling-2-Mini",
        .family = "Looped Transformer + DFlash2",
        .prebuilt_repo = "hutubros-lab/Inkling-2-Mini-XDNA2",
        .prebuilt_url = null,
        .bf16_repo = "thinkingmachines/Inkling-2-Mini",
        .recipe_repo = null,
        .serve_cmd = "serve-inkling2",
        .needs_kernels = .b4,
        .default_port = 8080,
        .supports_npu = true,
        .supports_cpu = true,
        .notes = "Looped transformer with optional DFlash2 drafter; runs on univ_b4 NPU or CPU.",
    },
    .{
        .id = "hy-mt3-1.8b",
        .name = "Hy-MT3-1.8B",
        .family = "Multilingual Translation",
        .prebuilt_repo = "hutubros-lab/Hy-MT3-1.8B-XDNA2",
        .prebuilt_url = null,
        .bf16_repo = "tencent/Hy-MT3-1.8B",
        .recipe_repo = "Mikehutu/trihelix-translate",
        .serve_cmd = "serve-hymt",
        .needs_kernels = .b4,
        .default_port = 8082,
        .supports_npu = true,
        .supports_cpu = true,
        .notes = "Offline translation server compatible with trihelix-translate extension (NPU or CPU).",
    },
    .{
        .id = "embeddinggemma-2",
        .name = "EmbeddingGemma-2",
        .family = "Multimodal Matryoshka Embeddings",
        .prebuilt_repo = "hutubros-lab/EmbeddingGemma-2-XDNA2",
        .prebuilt_url = null,
        .bf16_repo = "google/embeddinggemma-2",
        .recipe_repo = null,
        .serve_cmd = "serve-embed",
        .needs_kernels = .none,
        .default_port = 8086,
        .supports_npu = true,
        .supports_cpu = true,
        .notes = "768-d Text+Image+Video+Audio embeddings; prebuilt .xdna from Model Hub.",
    },
    .{
        .id = "clef-flash",
        .name = "Clef-Flash / Kev-4B",
        .family = "Single-Pass Structured Decision",
        .prebuilt_repo = "hutubros-lab/Kev-4B-XDNA2",
        .prebuilt_url = null,
        .bf16_repo = null,
        .recipe_repo = null,
        .serve_cmd = "serve-decision",
        .needs_kernels = .b16,
        .default_port = 8082,
        .supports_npu = true,
        .supports_cpu = true,
        .notes = "Single-pass /v1/systemone decision grading with optional .chead/.khead (univ_b16 or CPU).",
    },
    .{
        .id = "ace-music-v1-flash",
        .name = "ACE-Music-V1-Flash",
        .family = "LM + DSpark + DiT + Audio VAE",
        .prebuilt_repo = "hutubros-lab/ACE-Music-V1-Flash-XDNA2",
        .prebuilt_url = null,
        .bf16_repo = "ACE-Music/ACE-Music-V1-Flash",
        .recipe_repo = null,
        .serve_cmd = "serve-music",
        .needs_kernels = .b4,
        .default_port = 8099,
        .supports_npu = true,
        .supports_cpu = true,
        .notes = "End-to-end music generation studio with prebuilt .xdna weights.",
    },
    .{
        .id = "lfm3-1.7b",
        .name = "LFM3-1.7B",
        .family = "Hybrid ShortConv + GQA + DFlash2",
        .prebuilt_repo = null,
        .prebuilt_url = null,
        .bf16_repo = "LiquidAI/LFM3-1.7B",
        .recipe_repo = null,
        .serve_cmd = "serve-lfm3",
        .needs_kernels = .b16,
        .default_port = 8087,
        .supports_npu = true,
        .supports_cpu = true,
        .notes = "Hybrid ShortConv + Attention with N=15 DFlash2 tree drafter (univ_b4/b16 NPU or CPU).",
    },
};

pub fn findCatalogEntry(id_or_name: []const u8) ?CatalogEntry {
    for (OFFICIAL_CATALOG) |entry| {
        if (std.ascii.eqlIgnoreCase(entry.id, id_or_name) or std.ascii.eqlIgnoreCase(entry.name, id_or_name)) {
            return entry;
        }
    }
    return null;
}

// =============================================================================
// Validation & Path Helpers
// =============================================================================

pub const ValidationError = error{
    EmptyPath,
    PathTraversal,
    AbsolutePathNotAllowed,
    InvalidPathCharacter,
    InvalidRepoId,
    InvalidUrl,
    UnsupportedUrlScheme,
    DestinationOutsideModelsDir,
};

pub fn validateSafeRelativePath(rel: []const u8) ValidationError!void {
    if (rel.len == 0) return error.EmptyPath;
    if (rel[0] == '/' or rel[0] == '\\') return error.AbsolutePathNotAllowed;
    if (rel.len >= 2 and std.ascii.isAlphabetic(rel[0]) and rel[1] == ':') return error.AbsolutePathNotAllowed;

    for (rel) |c| {
        if (c == 0 or c < 0x20 or c == 0x7F or c == '\\') return error.InvalidPathCharacter;
    }

    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) return error.InvalidPathCharacter;
        if (std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return error.PathTraversal;
    }
}

pub fn validateRepoId(repo: []const u8) ValidationError!void {
    if (repo.len == 0) return error.InvalidRepoId;
    for (repo) |c| {
        if (c <= 0x20 or c == 0x7F or c == '\\' or c == '?' or c == '#' or c == ':') return error.InvalidRepoId;
    }
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return error.InvalidRepoId;
    if (std.mem.indexOfScalarPos(u8, repo, slash + 1, '/') != null) return error.InvalidRepoId;
    const owner = repo[0..slash];
    const name = repo[slash + 1 ..];
    if (owner.len == 0 or name.len == 0) return error.InvalidRepoId;
    if (std.mem.eql(u8, owner, ".") or std.mem.eql(u8, owner, "..")) return error.InvalidRepoId;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return error.InvalidRepoId;
}

pub fn validateHttpUrl(url: []const u8) ValidationError!void {
    if (url.len == 0) return error.InvalidUrl;
    for (url) |c| {
        if (c <= 0x20 or c == 0x7F) return error.InvalidUrl;
    }
    const uri = std.Uri.parse(url) catch return error.InvalidUrl;
    if (!std.ascii.eqlIgnoreCase(uri.scheme, "http") and !std.ascii.eqlIgnoreCase(uri.scheme, "https")) {
        return error.UnsupportedUrlScheme;
    }
    const host = uri.host orelse return error.InvalidUrl;
    if (host.isEmpty()) return error.InvalidUrl;
}

pub fn resolveSafeDestPath(allocator: std.mem.Allocator, base_dir: []const u8, rel_path: []const u8) ![]u8 {
    try validateSafeRelativePath(rel_path);
    var parts: std.ArrayList([]const u8) = .empty;
    defer parts.deinit(allocator);
    try parts.append(allocator, base_dir);
    var it = std.mem.splitScalar(u8, rel_path, '/');
    while (it.next()) |seg| {
        try parts.append(allocator, seg);
    }
    return std.fs.path.join(allocator, parts.items);
}

pub fn isPathWithinDir(allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, candidate: []const u8) !bool {
    if (candidate.len == 0) return false;
    for (candidate) |c| {
        if (c == 0 or c < 0x20 or c == 0x7F) return false;
    }
    // Reject obvious '..' segments up front even before filesystem resolution.
    var seg_it = std.mem.splitAny(u8, candidate, "/\\");
    while (seg_it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return false;
    }

    const base_real = std.Io.Dir.cwd().realPathFileAlloc(io, base_dir, allocator) catch null;
    defer if (base_real) |b| allocator.free(b);

    const base_norm = base_real orelse base_dir;

    const cand_abs = if (std.fs.path.isAbsolute(candidate))
        try allocator.dupe(u8, candidate)
    else
        try std.fs.path.resolve(allocator, &.{ base_norm, candidate });
    defer allocator.free(cand_abs);

    // If parent exists, verify canonicalized parent is inside base_norm.
    if (std.fs.path.dirname(cand_abs)) |parent| {
        if (std.Io.Dir.cwd().realPathFileAlloc(io, parent, allocator)) |parent_real| {
            defer allocator.free(parent_real);
            return pathHasPrefix(parent_real, base_norm);
        } else |_| {}
    }
    return pathHasPrefix(cand_abs, base_norm);
}

fn pathHasPrefix(path: []const u8, prefix: []const u8) bool {
    if (path.len < prefix.len) return false;
    const eq = if (comptime hrx.is_windows)
        std.ascii.eqlIgnoreCase(path[0..prefix.len], prefix)
    else
        std.mem.eql(u8, path[0..prefix.len], prefix);
    if (!eq) return false;
    if (path.len == prefix.len) return true;
    const sep = path[prefix.len];
    return sep == '/' or sep == '\\';
}

pub fn ensureDir(io: std.Io, dir_path: []const u8) !void {
    if (dir_path.len == 0) return error.EmptyPath;
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
}

// =============================================================================
// Platform Directory Resolvers
// =============================================================================

pub fn resolveModelsDir(allocator: std.mem.Allocator, io: std.Io) ![]u8 {
    _ = io;
    var buf: [2048]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_MODELS_DIR", &buf)) |v| {
        return allocator.dupe(u8, v);
    }
    if (comptime hrx.is_windows) {
        if (hrx.getEnv("LOCALAPPDATA", &buf)) |local_app| {
            return std.fs.path.join(allocator, &.{ local_app, "TriHelix", "models" });
        }
        if (hrx.getEnv("USERPROFILE", &buf)) |home| {
            return std.fs.path.join(allocator, &.{ home, "TriHelix", "models" });
        }
        return allocator.dupe(u8, ".\\trihelix-models");
    } else {
        if (hrx.getEnv("XDG_DATA_HOME", &buf)) |xdg| {
            return std.fs.path.join(allocator, &.{ xdg, "trihelix", "models" });
        }
        if (hrx.getEnv("HOME", &buf)) |home| {
            return std.fs.path.join(allocator, &.{ home, ".local", "share", "trihelix", "models" });
        }
        return allocator.dupe(u8, "./trihelix-models");
    }
}

fn dirExists(io: std.Io, dir_path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return false;
    d.close(io);
    return true;
}

fn dirHasXclbin(io: std.Io, dir_path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".xclbin")) return true;
    }
    return false;
}

pub fn dirHasFile(io: std.Io, dir_path: []const u8, file_name: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return false;
    defer d.close(io);
    const st = d.statFile(io, file_name, .{}) catch return false;
    return st.kind == .file;
}

pub fn discoverKernelsDir(allocator: std.mem.Allocator, io: std.Io, models_dir_opt: ?[]const u8) !?[]u8 {
    var env_buf: [2048]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_KERNELS_DIR", &env_buf)) |v| {
        if (dirExists(io, v)) return try allocator.dupe(u8, v);
    }

    var exe_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (std.process.executableDirPath(io, &exe_buf)) |dir_len| {
        const exe_dir = exe_buf[0..dir_len];
        const cand = try std.fs.path.join(allocator, &.{ exe_dir, "kernels" });
        if (dirHasXclbin(io, cand)) return cand;
        allocator.free(cand);
        const cand_sib = try std.fs.path.join(allocator, &.{ exe_dir, "..", "qwen4-npu-build-univ-b4" });
        if (dirHasXclbin(io, cand_sib)) return cand_sib;
        allocator.free(cand_sib);
    } else |_| {}

    if (dirHasXclbin(io, "kernels")) {
        return try allocator.dupe(u8, "kernels");
    }

    if (models_dir_opt) |mdir| {
        const cands = [_][]const []const u8{
            &.{ mdir, "kernels" },
            &.{ mdir, "..", "qwen4-npu-build-univ-b4" },
        };
        for (cands) |parts| {
            const cand = try std.fs.path.join(allocator, parts);
            if (dirHasXclbin(io, cand)) return cand;
            allocator.free(cand);
        }
    } else {
        const mdir = try resolveModelsDir(allocator, io);
        defer allocator.free(mdir);
        const cands = [_][]const []const u8{
            &.{ mdir, "kernels" },
            &.{ mdir, "..", "qwen4-npu-build-univ-b4" },
        };
        for (cands) |parts| {
            const cand = try std.fs.path.join(allocator, parts);
            if (dirHasXclbin(io, cand)) return cand;
            allocator.free(cand);
        }
    }

    return null;
}

fn checkDirWithRequiredFile(allocator: std.mem.Allocator, io: std.Io, cand: []u8, req_file: []const u8) ?[]u8 {
    if (dirHasFile(io, cand, req_file)) return cand;
    allocator.free(cand);
    return null;
}

fn discoverSiblingKernelDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    models_dir_opt: ?[]const u8,
    kernels_b4_opt: ?[]const u8,
    env_var: [*:0]const u8,
    req_file: []const u8,
    exe_rel: []const u8,
    sibling_name: []const u8,
    b4_suffix_replace: ?[]const u8,
) !?[]u8 {
    var env_buf: [2048]u8 = undefined;
    if (hrx.getEnvCompat(env_var, &env_buf)) |v| {
        if (v.len > 0 and dirHasFile(io, v, req_file)) return try allocator.dupe(u8, v);
    }

    if (kernels_b4_opt) |b4| {
        if (b4.len > 0 and !std.ascii.eqlIgnoreCase(b4, "cpu")) {
            if (b4_suffix_replace) |rep| {
                if (std.mem.endsWith(u8, b4, "-b4")) {
                    const base = b4[0 .. b4.len - 3];
                    const cand = try std.fmt.allocPrint(allocator, "{s}{s}", .{ base, rep });
                    if (checkDirWithRequiredFile(allocator, io, cand, req_file)) |ok| return ok;
                }
            }
            for ([_][]const u8{ exe_rel, sibling_name }) |sub| {
                const cand = try std.fs.path.join(allocator, &.{ b4, "..", sub });
                if (checkDirWithRequiredFile(allocator, io, cand, req_file)) |ok| return ok;
            }
            // Resolve symlinks (e.g. %LOCALAPPDATA%\TriHelix\bin\kernels -> ...\qwen4-npu-build-univ-b4)
            if (std.Io.Dir.cwd().realPathFileAlloc(io, b4, allocator)) |real_b4| {
                defer allocator.free(real_b4);
                if (b4_suffix_replace) |rep| {
                    if (std.mem.endsWith(u8, real_b4, "-b4")) {
                        const base = real_b4[0 .. real_b4.len - 3];
                        const cand = try std.fmt.allocPrint(allocator, "{s}{s}", .{ base, rep });
                        if (checkDirWithRequiredFile(allocator, io, cand, req_file)) |ok| return ok;
                    }
                }
                if (std.fs.path.dirname(real_b4)) |parent| {
                    for ([_][]const u8{ sibling_name, exe_rel }) |sub| {
                        const cand = try std.fs.path.join(allocator, &.{ parent, sub });
                        if (checkDirWithRequiredFile(allocator, io, cand, req_file)) |ok| return ok;
                    }
                }
            } else |_| {}
        }
    }

    var exe_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    if (std.process.executableDirPath(io, &exe_buf)) |dir_len| {
        const exe_dir = exe_buf[0..dir_len];
        for ([_][]const []const u8{
            &.{ exe_dir, exe_rel },
            &.{ exe_dir, "..", sibling_name },
        }) |parts| {
            const cand = try std.fs.path.join(allocator, parts);
            if (checkDirWithRequiredFile(allocator, io, cand, req_file)) |ok| return ok;
        }
    } else |_| {}

    if (dirHasFile(io, exe_rel, req_file)) {
        return try allocator.dupe(u8, exe_rel);
    }

    const owned_mdir: ?[]u8 = if (models_dir_opt == null) try resolveModelsDir(allocator, io) else null;
    defer if (owned_mdir) |m| allocator.free(m);
    const mdir = models_dir_opt orelse owned_mdir.?;
    for ([_][]const []const u8{
        &.{ mdir, exe_rel },
        &.{ mdir, "..", sibling_name },
        &.{ mdir, "..", exe_rel },
    }) |parts| {
        const cand = try std.fs.path.join(allocator, parts);
        if (checkDirWithRequiredFile(allocator, io, cand, req_file)) |ok| return ok;
    }

    return null;
}

pub fn discoverKernelsB16Dir(allocator: std.mem.Allocator, io: std.Io, models_dir_opt: ?[]const u8, kernels_b4_opt: ?[]const u8) !?[]u8 {
    return discoverSiblingKernelDir(
        allocator,
        io,
        models_dir_opt,
        kernels_b4_opt,
        "TRIHELIX_UNIV_B16_DIR",
        "universal_int4_b16.xclbin",
        "kernels-b16",
        "qwen4-npu-build-univ-b16",
        "-b16",
    );
}

pub fn discoverCascade3NpuDir(allocator: std.mem.Allocator, io: std.Io, models_dir_opt: ?[]const u8, kernels_b4_opt: ?[]const u8) !?[]u8 {
    return discoverSiblingKernelDir(
        allocator,
        io,
        models_dir_opt,
        kernels_b4_opt,
        "TRIHELIX_CASCADE3_NPU_DIR",
        "universal_cascade3_b8.xclbin",
        "kernels-cascade3",
        "cascade3-npu-build",
        null,
    );
}

// =============================================================================
// Local Workspace Scanner & `.xdna` Inspector
// =============================================================================

pub const LocalModelKind = enum {
    xdna,
    gguf,
    safetensors_dir,

    pub fn label(self: LocalModelKind) []const u8 {
        return switch (self) {
            .xdna => "xdna",
            .gguf => "gguf",
            .safetensors_dir => "safetensors",
        };
    }
};

pub const LocalModelEntry = struct {
    name: []const u8,
    path: []const u8,
    kind: LocalModelKind,
    size_bytes: u64,
    xdna_version: ?u32 = null,
    xdna_n_tensors: ?u32 = null,
    xdna_flags: ?u32 = null,
    xdna_arch: ?[]const u8 = null,
    safetensors_model_type: ?[]const u8 = null,
    safetensors_shards: u32 = 0,
    valid: bool = true,
};

pub fn freeLocalModels(allocator: std.mem.Allocator, items: []LocalModelEntry) void {
    for (items) |it| {
        allocator.free(it.name);
        allocator.free(it.path);
        if (it.xdna_arch) |s| allocator.free(s);
        if (it.safetensors_model_type) |s| allocator.free(s);
    }
    allocator.free(items);
}

pub const XdnaTensorSummary = struct {
    name: []const u8,
    dtype: []const u8,
    ndims: u32,
    dims: [4]u32,
    data_offset: u64,
    byte_len: u64,
    aligned_4k: bool,
    rmse: f32,
    cos: f32,
};

pub const XdnaSummary = struct {
    path: []const u8,
    file_size: u64,
    version: u32,
    flags: u32,
    n_tensors: u32,
    n_kv: u32,
    checksum_ok: bool,
    all_aligned_4k: bool,
    arch: ?[]const u8,
    avg_cos: f64,
    min_cos: f32,
    max_rmse: f32,
    tensors: []XdnaTensorSummary,

    pub fn deinit(self: *XdnaSummary, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        if (self.arch) |a| allocator.free(a);
        for (self.tensors) |t| {
            allocator.free(t.name);
        }
        allocator.free(self.tensors);
    }
};

fn dtypeDisplayName(raw_dtype: u32) []const u8 {
    return switch (raw_dtype) {
        0 => "F32",
        1 => "F16",
        2 => "BF16",
        3 => "IRON_INT4(mi=4)",
        4 => "IRON_INT4(mi=8)",
        5 => "IRON_INT4(mi=32)",
        6 => "PLANAR_Q8_BF16",
        7 => "RAW_BYTES",
        8 => "Q8_0",
        9 => "PLANAR_Q4_BF16",
        10 => "Q4_G32_ROW",
        else => "UNKNOWN",
    };
}

pub fn inspectXdnaSummary(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !XdnaSummary {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false });
    defer file.close(io);

    const st = try file.stat(io);
    if (st.size < @sizeOf(xfmt.XdnaHeader)) return error.InvalidXdnaFile;

    var hdr_bytes: [@sizeOf(xfmt.XdnaHeader)]u8 = undefined;
    const got_hdr = try file.readPositionalAll(io, &hdr_bytes, 0);
    if (got_hdr < @sizeOf(xfmt.XdnaHeader)) return error.InvalidXdnaFile;

    var hdr: xfmt.XdnaHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_bytes);
    if (!std.mem.eql(u8, &hdr.magic, &xfmt.MAGIC)) return error.BadXdnaMagic;
    if (hdr.version != xfmt.VERSION) return error.UnsupportedXdnaVersion;

    const kv_end = std.math.add(u64, hdr.kv_offset, hdr.kv_bytes) catch return error.TruncatedXdnaFile;
    const tbl_len = std.math.mul(u64, hdr.n_tensors, @sizeOf(xfmt.XdnaTensorEntry)) catch return error.TruncatedXdnaFile;
    const tbl_end = std.math.add(u64, hdr.table_offset, tbl_len) catch return error.TruncatedXdnaFile;
    if (kv_end > st.size or tbl_end > st.size or hdr.data_offset > st.size) return error.TruncatedXdnaFile;
    if (hdr.kv_bytes > 16 * 1024 * 1024 or tbl_len > 64 * 1024 * 1024) return error.HeaderTooLarge;

    const kv_buf = try allocator.alloc(u8, @intCast(hdr.kv_bytes));
    defer allocator.free(kv_buf);
    if (hdr.kv_bytes > 0) {
        const kv_got = try file.readPositionalAll(io, kv_buf, hdr.kv_offset);
        if (kv_got != kv_buf.len) return error.TruncatedXdnaFile;
    }

    const tbl_buf = try allocator.alloc(u8, @intCast(tbl_len));
    defer allocator.free(tbl_buf);
    if (tbl_len > 0) {
        const tbl_got = try file.readPositionalAll(io, tbl_buf, hdr.table_offset);
        if (tbl_got != tbl_buf.len) return error.TruncatedXdnaFile;
    }

    var csum = xfmt.fnv1a64(xfmt.FNV_OFFSET_BASIS, kv_buf);
    csum = xfmt.fnv1a64(csum, tbl_buf);
    const checksum_ok = (csum == hdr.checksum);

    // Extract optional "arch" KV entry
    var arch_opt: ?[]const u8 = null;
    errdefer if (arch_opt) |ao| allocator.free(ao);
    {
        var p: usize = 0;
        var kvi: u32 = 0;
        while (kvi < hdr.n_kv and p + 8 <= kv_buf.len) : (kvi += 1) {
            const klen = std.mem.readInt(u16, kv_buf[p..][0..2], .little);
            const ty = kv_buf[p + 2];
            const vlen = std.mem.readInt(u32, kv_buf[p + 4 ..][0..4], .little);
            p += 8;
            if (p + klen + vlen > kv_buf.len) break;
            const key = kv_buf[p .. p + klen];
            p += klen;
            const val = kv_buf[p .. p + vlen];
            p += vlen;
            if (ty == @intFromEnum(xfmt.KvType.str_val) and std.mem.eql(u8, key, "arch") and arch_opt == null) {
                arch_opt = try allocator.dupe(u8, val);
            }
        }
    }

    const tensors = try allocator.alloc(XdnaTensorSummary, hdr.n_tensors);
    var parsed_count: usize = 0;
    errdefer {
        for (tensors[0..parsed_count]) |t| allocator.free(t.name);
        allocator.free(tensors);
    }

    var all_aligned = true;
    var cos_sum: f64 = 0.0;
    var min_cos: f32 = 1.0;
    var max_rmse: f32 = 0.0;

    for (0..hdr.n_tensors) |i| {
        const eo = i * @sizeOf(xfmt.XdnaTensorEntry);
        var e: xfmt.XdnaTensorEntry = undefined;
        @memcpy(std.mem.asBytes(&e), tbl_buf[eo .. eo + @sizeOf(xfmt.XdnaTensorEntry)]);
        const end_off = std.math.add(u64, e.data_offset, e.byte_len) catch return error.TruncatedXdnaTensor;
        if (end_off > st.size) return error.TruncatedXdnaTensor;

        const aligned_4k = (e.data_offset % xfmt.DATA_ALIGN) == 0;
        if (!aligned_4k) all_aligned = false;
        cos_sum += @as(f64, e.cos_f32);
        if (e.cos_f32 < min_cos) min_cos = e.cos_f32;
        if (e.rmse_f32 > max_rmse) max_rmse = e.rmse_f32;

        tensors[i] = .{
            .name = try allocator.dupe(u8, e.nameSlice()),
            .dtype = dtypeDisplayName(e.dtype),
            .ndims = e.ndims,
            .dims = e.dims,
            .data_offset = e.data_offset,
            .byte_len = e.byte_len,
            .aligned_4k = aligned_4k,
            .rmse = e.rmse_f32,
            .cos = e.cos_f32,
        };
        parsed_count += 1;
    }

    return .{
        .path = try allocator.dupe(u8, path),
        .file_size = st.size,
        .version = hdr.version,
        .flags = hdr.flags,
        .n_tensors = hdr.n_tensors,
        .n_kv = hdr.n_kv,
        .checksum_ok = checksum_ok,
        .all_aligned_4k = all_aligned,
        .arch = arch_opt,
        .avg_cos = if (hdr.n_tensors > 0) cos_sum / @as(f64, @floatFromInt(hdr.n_tensors)) else 1.0,
        .min_cos = min_cos,
        .max_rmse = max_rmse,
        .tensors = tensors,
    };
}

fn inspectXdnaQuick(allocator: std.mem.Allocator, io: std.Io, path: []const u8, file_size: u64) !struct {
    valid: bool,
    version: ?u32,
    n_tensors: ?u32,
    flags: ?u32,
    arch: ?[]const u8,
} {
    var file = std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false }) catch {
        return .{ .valid = false, .version = null, .n_tensors = null, .flags = null, .arch = null };
    };
    defer file.close(io);

    if (file_size < @sizeOf(xfmt.XdnaHeader)) {
        return .{ .valid = false, .version = null, .n_tensors = null, .flags = null, .arch = null };
    }
    var hdr_bytes: [@sizeOf(xfmt.XdnaHeader)]u8 = undefined;
    const got = file.readPositionalAll(io, &hdr_bytes, 0) catch {
        return .{ .valid = false, .version = null, .n_tensors = null, .flags = null, .arch = null };
    };
    if (got < @sizeOf(xfmt.XdnaHeader)) {
        return .{ .valid = false, .version = null, .n_tensors = null, .flags = null, .arch = null };
    }
    var hdr: xfmt.XdnaHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_bytes);
    if (!std.mem.eql(u8, &hdr.magic, &xfmt.MAGIC) or hdr.version != xfmt.VERSION) {
        return .{ .valid = false, .version = hdr.version, .n_tensors = hdr.n_tensors, .flags = hdr.flags, .arch = null };
    }

    var arch: ?[]const u8 = null;
    if (hdr.kv_bytes > 0 and hdr.kv_bytes <= 256 * 1024 and hdr.kv_offset + hdr.kv_bytes <= file_size) {
        if (allocator.alloc(u8, @intCast(hdr.kv_bytes))) |kv_buf| {
            defer allocator.free(kv_buf);
            if (file.readPositionalAll(io, kv_buf, hdr.kv_offset)) |kg| {
                if (kg == kv_buf.len) {
                    var p: usize = 0;
                    var kvi: u32 = 0;
                    while (kvi < hdr.n_kv and p + 8 <= kv_buf.len) : (kvi += 1) {
                        const klen = std.mem.readInt(u16, kv_buf[p..][0..2], .little);
                        const ty = kv_buf[p + 2];
                        const vlen = std.mem.readInt(u32, kv_buf[p + 4 ..][0..4], .little);
                        p += 8;
                        if (p + klen + vlen > kv_buf.len) break;
                        const key = kv_buf[p .. p + klen];
                        p += klen;
                        const val = kv_buf[p .. p + vlen];
                        p += vlen;
                        if (ty == @intFromEnum(xfmt.KvType.str_val) and std.mem.eql(u8, key, "arch")) {
                            arch = try allocator.dupe(u8, val);
                            break;
                        }
                    }
                }
            } else |_| {}
        } else |_| {}
    }

    return .{
        .valid = true,
        .version = hdr.version,
        .n_tensors = hdr.n_tensors,
        .flags = hdr.flags,
        .arch = arch,
    };
}

fn checkGgufMagic(io: std.Io, path: []const u8) bool {
    var file = std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false }) catch return false;
    defer file.close(io);
    var magic: [4]u8 = undefined;
    const got = file.readPositionalAll(io, &magic, 0) catch return false;
    return got == 4 and std.mem.eql(u8, &magic, "GGUF");
}

fn extractConfigModelType(allocator: std.mem.Allocator, io: std.Io, config_path: []const u8) ?[]const u8 {
    var file = std.Io.Dir.cwd().openFile(io, config_path, .{ .allow_directory = false }) catch return null;
    defer file.close(io);
    const st = file.stat(io) catch return null;
    if (st.size == 0 or st.size > 2 * 1024 * 1024) return null;
    const buf = allocator.alloc(u8, @intCast(st.size)) catch return null;
    defer allocator.free(buf);
    const got = file.readPositionalAll(io, buf, 0) catch return null;
    if (got != buf.len) return null;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, buf, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    if (parsed.value.object.get("model_type")) |mt| {
        if (mt == .string) {
            return allocator.dupe(u8, mt.string) catch null;
        }
    }
    return null;
}

fn scanDirForModels(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    display_prefix: []const u8,
    depth: usize,
    out: *std.ArrayList(LocalModelEntry),
) !void {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir, error.AccessDenied, error.PermissionDenied => return,
        else => return err,
    };
    defer dir.close(io);

    var has_config_json = false;
    var shard_count: u32 = 0;
    var shard_bytes: u64 = 0;

    var subdirs: std.ArrayList([]u8) = .empty;
    defer {
        for (subdirs.items) |s| allocator.free(s);
        subdirs.deinit(allocator);
    }

    var it = dir.iterate();
    while (true) {
        const entry = (it.next(io) catch |err| switch (err) {
            error.AccessDenied, error.PermissionDenied => break,
            else => return err,
        }) orelse break;
        if (std.mem.startsWith(u8, entry.name, ".")) continue;
        if (std.mem.endsWith(u8, entry.name, ".incomplete")) continue;

        if (entry.kind == .directory) {
            if (depth < 2) {
                try subdirs.append(allocator, try allocator.dupe(u8, entry.name));
            }
            continue;
        }
        if (entry.kind != .file) continue;

        const full_path = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
        errdefer allocator.free(full_path);

        const st = dir.statFile(io, entry.name, .{}) catch {
            allocator.free(full_path);
            continue;
        };

        if (std.mem.eql(u8, entry.name, "config.json")) {
            has_config_json = true;
            allocator.free(full_path);
            continue;
        }
        if (std.mem.endsWith(u8, entry.name, ".safetensors")) {
            shard_count += 1;
            shard_bytes += st.size;
            allocator.free(full_path);
            continue;
        }

        if (std.mem.endsWith(u8, entry.name, ".xdna")) {
            const disp_name = if (display_prefix.len > 0)
                try std.fmt.allocPrint(allocator, "{s}/{s}", .{ display_prefix, entry.name })
            else
                try allocator.dupe(u8, entry.name);
            errdefer allocator.free(disp_name);
            const info = try inspectXdnaQuick(allocator, io, full_path, st.size);
            try out.append(allocator, .{
                .name = disp_name,
                .path = full_path,
                .kind = .xdna,
                .size_bytes = st.size,
                .xdna_version = info.version,
                .xdna_n_tensors = info.n_tensors,
                .xdna_flags = info.flags,
                .xdna_arch = info.arch,
                .valid = info.valid,
            });
            continue;
        }

        if (std.mem.endsWith(u8, entry.name, ".gguf")) {
            const disp_name = if (display_prefix.len > 0)
                try std.fmt.allocPrint(allocator, "{s}/{s}", .{ display_prefix, entry.name })
            else
                try allocator.dupe(u8, entry.name);
            errdefer allocator.free(disp_name);
            const valid_gguf = checkGgufMagic(io, full_path);
            try out.append(allocator, .{
                .name = disp_name,
                .path = full_path,
                .kind = .gguf,
                .size_bytes = st.size,
                .valid = valid_gguf,
            });
            continue;
        }

        allocator.free(full_path);
    }

    if (depth > 0 and has_config_json and shard_count > 0) {
        const cfg_path = try std.fs.path.join(allocator, &.{ dir_path, "config.json" });
        defer allocator.free(cfg_path);
        const mt = extractConfigModelType(allocator, io, cfg_path);
        const disp = if (display_prefix.len > 0)
            try allocator.dupe(u8, display_prefix)
        else
            try allocator.dupe(u8, std.fs.path.basename(dir_path));
        const pcopy = try allocator.dupe(u8, dir_path);
        try out.append(allocator, .{
            .name = disp,
            .path = pcopy,
            .kind = .safetensors_dir,
            .size_bytes = shard_bytes,
            .safetensors_model_type = mt,
            .safetensors_shards = shard_count,
            .valid = true,
        });
    }

    for (subdirs.items) |sub| {
        const sub_full = try std.fs.path.join(allocator, &.{ dir_path, sub });
        defer allocator.free(sub_full);
        const sub_disp = if (display_prefix.len > 0)
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ display_prefix, sub })
        else
            try allocator.dupe(u8, sub);
        defer allocator.free(sub_disp);
        try scanDirForModels(allocator, io, sub_full, sub_disp, depth + 1, out);
    }
}

pub fn scanLocalModels(allocator: std.mem.Allocator, io: std.Io, models_dir: []const u8) ![]LocalModelEntry {
    var list: std.ArrayList(LocalModelEntry) = .empty;
    errdefer {
        for (list.items) |it| {
            allocator.free(it.name);
            allocator.free(it.path);
            if (it.xdna_arch) |s| allocator.free(s);
            if (it.safetensors_model_type) |s| allocator.free(s);
        }
        list.deinit(allocator);
    }

    try scanDirForModels(allocator, io, models_dir, "", 0, &list);

    std.sort.pdq(LocalModelEntry, list.items, {}, struct {
        fn lessThan(_: void, a: LocalModelEntry, b: LocalModelEntry) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    }.lessThan);

    return list.toOwnedSlice(allocator);
}

// =============================================================================
// Hugging Face Filtering & Resumable HTTP/HTTPS Downloader
// =============================================================================

pub const ProgressInfo = struct {
    bytes_done: u64,
    bytes_total: ?u64,
    current_file: []const u8,
    files_done: usize,
    files_total: usize,
};

pub const ProgressFn = *const fn (ctx: ?*anyopaque, info: ProgressInfo) void;

pub const DownloadMode = enum {
    auto,
    prebuilt,
    safetensors,
};

pub const DownloadResult = struct {
    output_path: []const u8,
    bytes_downloaded: u64,
    files_downloaded: usize,
    sha256_verified: bool,

    pub fn deinit(self: *DownloadResult, allocator: std.mem.Allocator) void {
        allocator.free(self.output_path);
    }
};

pub const HfFileInfo = struct {
    path: []const u8,
    size: u64,
    sha256_hex: ?[]const u8,
};

pub fn getHfEndpoint(allocator: std.mem.Allocator) ![]u8 {
    var buf: [1024]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_HF_ENDPOINT", &buf)) |v| {
        const trimmed = std.mem.trimEnd(u8, v, "/");
        if (trimmed.len > 0) return allocator.dupe(u8, trimmed);
    }
    if (hrx.getEnv("HF_ENDPOINT", &buf)) |v| {
        const trimmed = std.mem.trimEnd(u8, v, "/");
        if (trimmed.len > 0) return allocator.dupe(u8, trimmed);
    }
    return allocator.dupe(u8, "https://huggingface.co");
}

pub fn getHfToken(allocator: std.mem.Allocator) !?[]u8 {
    var buf: [1024]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_HF_TOKEN", &buf)) |v| {
        if (v.len > 0) return try allocator.dupe(u8, v);
    }
    if (hrx.getEnv("HF_TOKEN", &buf)) |v| {
        if (v.len > 0) return try allocator.dupe(u8, v);
    }
    return null;
}

pub fn shouldIncludeHfPrebuiltFile(rel_path: []const u8) bool {
    validateSafeRelativePath(rel_path) catch return false;
    if (hasExcludedPrefixOrSegment(rel_path)) return false;
    const base = std.fs.path.basename(rel_path);
    if (std.mem.endsWith(u8, base, ".xdna") or
        std.mem.endsWith(u8, base, ".gguf") or
        std.mem.endsWith(u8, base, ".khead") or
        std.mem.endsWith(u8, base, ".chead"))
    {
        return true;
    }
    return isMetadataJsonOrTokenizer(base);
}

pub fn shouldIncludeHfSafetensorsFile(rel_path: []const u8) bool {
    validateSafeRelativePath(rel_path) catch return false;
    if (hasExcludedPrefixOrSegment(rel_path)) return false;
    const base = std.fs.path.basename(rel_path);
    if (std.mem.startsWith(u8, base, "flax_model") or
        std.mem.startsWith(u8, base, "tf_model") or
        std.mem.startsWith(u8, base, "rust_model"))
    {
        return false;
    }
    if (std.mem.endsWith(u8, base, ".bin") or
        std.mem.endsWith(u8, base, ".pt") or
        std.mem.endsWith(u8, base, ".pth") or
        std.mem.endsWith(u8, base, ".ckpt") or
        std.mem.endsWith(u8, base, ".h5") or
        std.mem.endsWith(u8, base, ".msgpack"))
    {
        return false;
    }
    if (std.mem.endsWith(u8, base, ".safetensors")) return true;
    return isMetadataJsonOrTokenizer(base);
}

fn hasExcludedPrefixOrSegment(rel_path: []const u8) bool {
    var it = std.mem.splitScalar(u8, rel_path, '/');
    while (it.next()) |seg| {
        if (std.mem.startsWith(u8, seg, ".git")) return true;
        if (std.ascii.eqlIgnoreCase(seg, "original") or
            std.ascii.eqlIgnoreCase(seg, "onnx") or
            std.ascii.eqlIgnoreCase(seg, "flax") or
            std.ascii.eqlIgnoreCase(seg, "tf"))
        {
            return true;
        }
    }
    return false;
}

fn isMetadataJsonOrTokenizer(base: []const u8) bool {
    const exact = [_][]const u8{
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "vocab.json",
        "merges.txt",
        "preprocessor_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
    };
    for (exact) |e| {
        if (std.mem.eql(u8, base, e)) return true;
    }
    return false;
}

fn computeFileSha256Hex(io: std.Io, path: []const u8, out_hex: *[64]u8) !void {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false });
    defer file.close(io);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var off: u64 = 0;
    while (true) {
        const n = try file.readPositionalAll(io, &buf, off);
        if (n == 0) break;
        hasher.update(buf[0..n]);
        off += n;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    const hex_chars = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        out_hex[i * 2] = hex_chars[b >> 4];
        out_hex[i * 2 + 1] = hex_chars[b & 0x0F];
    }
}

fn parseContentRangeTotal(val: []const u8) ?u64 {
    // e.g. "bytes 100-199/200" or "bytes */200"
    const slash = std.mem.lastIndexOfScalar(u8, val, '/') orelse return null;
    const total_str = std.mem.trim(u8, val[slash + 1 ..], " \t");
    if (std.mem.eql(u8, total_str, "*")) return null;
    return std.fmt.parseInt(u64, total_str, 10) catch null;
}

fn sameOriginOrParentHost(orig_uri: std.Uri, next_uri: std.Uri) bool {
    if (!std.ascii.eqlIgnoreCase(orig_uri.scheme, next_uri.scheme)) return false;
    var orig_buf: [std.Io.net.HostName.max_len]u8 = undefined;
    var next_buf: [std.Io.net.HostName.max_len]u8 = undefined;
    const orig_host = std.Io.net.HostName.fromUri(orig_uri, &orig_buf) catch return false;
    const next_host = std.Io.net.HostName.fromUri(next_uri, &next_buf) catch return false;
    return orig_host.sameParentDomain(next_host) and (orig_uri.port == next_uri.port);
}

const RedirectedRequest = struct {
    req: std.http.Client.Request,
    resp: std.http.Client.Response,
    buf_a: [8192]u8 = undefined,
    buf_b: [8192]u8 = undefined,

    fn deinit(self: *RedirectedRequest) void {
        self.req.deinit();
    }
};

fn startGetFollowingRedirects(
    client: *std.http.Client,
    url: []const u8,
    extra_headers: []const std.http.Header,
    auth_header_val: ?[]const u8,
    out: *RedirectedRequest,
) !void {
    const initial_uri = std.Uri.parse(url) catch return error.InvalidUrl;
    var cur_uri = initial_uri;
    var send_auth = (auth_header_val != null);
    var use_buf_a = true;

    var hops: u8 = 0;
    while (true) {
        var hdrs: std.http.Client.Request.Headers = .{};
        if (send_auth) {
            if (auth_header_val) |av| {
                hdrs.authorization = .{ .override = av };
            }
        }
        var req = try client.request(.GET, cur_uri, .{
            .redirect_behavior = .unhandled,
            .headers = hdrs,
            .extra_headers = extra_headers,
            .keep_alive = false,
        });
        errdefer req.deinit();

        try req.sendBodiless();
        const resp = try req.receiveHead(&.{});

        if (resp.head.status.class() == .redirect) {
            const loc = resp.head.location orelse {
                out.req = req;
                out.resp = resp;
                out.resp.request = &out.req;
                return;
            };
            if (hops >= 5) {
                req.deinit();
                return error.TooManyHttpRedirects;
            }
            const target_buf: *[8192]u8 = if (use_buf_a) &out.buf_a else &out.buf_b;
            use_buf_a = !use_buf_a;
            if (loc.len > target_buf.len) {
                req.deinit();
                return error.HttpRedirectLocationOversize;
            }
            @memcpy(target_buf[0..loc.len], loc);
            var slice: []u8 = target_buf[0..];
            const next_uri = cur_uri.resolveInPlace(loc.len, &slice) catch {
                req.deinit();
                return error.HttpRedirectLocationInvalid;
            };
            if (!std.ascii.eqlIgnoreCase(next_uri.scheme, "http") and !std.ascii.eqlIgnoreCase(next_uri.scheme, "https")) {
                req.deinit();
                return error.UnsupportedUrlScheme;
            }
            if (!sameOriginOrParentHost(initial_uri, next_uri)) {
                send_auth = false;
            }
            req.deinit();
            cur_uri = next_uri;
            hops += 1;
            continue;
        }

        out.req = req;
        out.resp = resp;
        out.resp.request = &out.req;
        return;
    }
}

pub fn downloadFileResumable(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    dest_path: []const u8,
    expected_sha256_hex: ?[]const u8,
    hf_token: ?[]const u8,
    progress_cb: ?ProgressFn,
    progress_ctx: ?*anyopaque,
    files_done: usize,
    files_total: usize,
    label: []const u8,
) !struct { bytes: u64, sha256_verified: bool } {
    try validateHttpUrl(url);

    // If final file already exists and matches expected SHA-256, return immediately.
    if (expected_sha256_hex) |exp| {
        if (exp.len == 64) {
            if (std.Io.Dir.cwd().statFile(io, dest_path, .{})) |st| {
                var got_hex: [64]u8 = undefined;
                if (computeFileSha256Hex(io, dest_path, &got_hex)) |_| {
                    if (std.ascii.eqlIgnoreCase(&got_hex, exp)) {
                        if (progress_cb) |cb| cb(progress_ctx, .{
                            .bytes_done = st.size,
                            .bytes_total = st.size,
                            .current_file = label,
                            .files_done = files_done,
                            .files_total = files_total,
                        });
                        return .{ .bytes = st.size, .sha256_verified = true };
                    }
                } else |_| {}
            } else |_| {}
        }
    }

    if (std.fs.path.dirname(dest_path)) |parent| {
        if (parent.len > 0) try ensureDir(io, parent);
    }

    const inc_path = try std.fmt.allocPrint(allocator, "{s}.incomplete", .{dest_path});
    defer allocator.free(inc_path);

    var existing_len: u64 = 0;
    if (std.Io.Dir.cwd().statFile(io, inc_path, .{})) |st| {
        if (st.kind == .file) existing_len = st.size;
    } else |_| {}

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var auth_header_val: ?[]u8 = null;
    defer if (auth_header_val) |v| allocator.free(v);
    if (hf_token) |tok| {
        if (tok.len > 0) {
            auth_header_val = try std.fmt.allocPrint(allocator, "Bearer {s}", .{tok});
        }
    }

    var attempt: u8 = 0;
    var total_bytes: u64 = existing_len;
    while (attempt < 2) : (attempt += 1) {
        var range_buf: [64]u8 = undefined;
        var extra_buf: [1]std.http.Header = undefined;
        var extra_headers: []const std.http.Header = &.{};
        if (existing_len > 0) {
            const rval = try std.fmt.bufPrint(&range_buf, "bytes={d}-", .{existing_len});
            extra_buf[0] = .{ .name = "range", .value = rval };
            extra_headers = extra_buf[0..1];
        }

        var rr: RedirectedRequest = undefined;
        try startGetFollowingRedirects(&client, url, extra_headers, auth_header_val, &rr);
        defer rr.deinit();
        var resp = &rr.resp;

        switch (resp.head.status) {
            .unauthorized => return error.AuthenticationRequired,
            .forbidden => return error.AccessDenied,
            .not_found => return error.HttpNotFound,
            .range_not_satisfiable => {
                // Check if Content-Range says file is already complete at existing_len
                var cr_total: ?u64 = null;
                var hit = resp.head.iterateHeaders();
                while (hit.next()) |h| {
                    if (std.ascii.eqlIgnoreCase(h.name, "content-range")) {
                        cr_total = parseContentRangeTotal(h.value);
                    }
                }
                if (cr_total != null and cr_total.? == existing_len) {
                    total_bytes = existing_len;
                    break;
                }
                // Otherwise delete incomplete and retry from byte 0
                std.Io.Dir.cwd().deleteFile(io, inc_path) catch {};
                existing_len = 0;
                continue;
            },
            .ok, .partial_content => {},
            else => return error.HttpError,
        }

        const is_partial = (resp.head.status == .partial_content);
        var expected_total: ?u64 = null;
        if (is_partial) {
            var hit = resp.head.iterateHeaders();
            while (hit.next()) |h| {
                if (std.ascii.eqlIgnoreCase(h.name, "content-range")) {
                    expected_total = parseContentRangeTotal(h.value);
                }
            }
            if (expected_total == null and resp.head.content_length != null) {
                expected_total = existing_len + resp.head.content_length.?;
            }
        } else {
            expected_total = resp.head.content_length;
            existing_len = 0;
        }

        var file = if (is_partial and existing_len > 0)
            try std.Io.Dir.cwd().openFile(io, inc_path, .{ .mode = .read_write, .allow_directory = false })
        else
            try std.Io.Dir.cwd().createFile(io, inc_path, .{ .read = true, .truncate = true });
        defer file.close(io);

        var write_off: u64 = if (is_partial) existing_len else 0;

        var decomp_buf: []u8 = &.{};
        defer if (decomp_buf.len > 0) allocator.free(decomp_buf);
        switch (resp.head.content_encoding) {
            .identity => {},
            .zstd => decomp_buf = try allocator.alloc(u8, std.compress.zstd.default_window_len),
            .deflate, .gzip => decomp_buf = try allocator.alloc(u8, std.compress.flate.max_window_len),
            .compress => return error.UnsupportedCompressionMethod,
        }

        var transfer_buf: [8192]u8 = undefined;
        var decompress: std.http.Decompress = undefined;
        const body_reader = resp.readerDecompressing(&transfer_buf, &decompress, decomp_buf);

        var chunk: [64 * 1024]u8 = undefined;
        var last_cb_bytes: u64 = write_off;
        while (true) {
            const n = body_reader.readSliceShort(&chunk) catch |err| switch (err) {
                error.ReadFailed => return resp.bodyErr() orelse error.ReadFailed,
            };
            if (n == 0) break;
            try file.writePositionalAll(io, chunk[0..n], write_off);
            write_off += n;
            if (progress_cb) |cb| {
                if (write_off - last_cb_bytes >= 256 * 1024 or (expected_total != null and write_off >= expected_total.?)) {
                    last_cb_bytes = write_off;
                    cb(progress_ctx, .{
                        .bytes_done = write_off,
                        .bytes_total = expected_total,
                        .current_file = label,
                        .files_done = files_done,
                        .files_total = files_total,
                    });
                }
            }
        }
        total_bytes = write_off;
        if (progress_cb) |cb| {
            cb(progress_ctx, .{
                .bytes_done = total_bytes,
                .bytes_total = expected_total orelse total_bytes,
                .current_file = label,
                .files_done = files_done,
                .files_total = files_total,
            });
        }
        break;
    }

    var sha_verified = false;
    if (expected_sha256_hex) |exp| {
        if (exp.len == 64) {
            var got_hex: [64]u8 = undefined;
            try computeFileSha256Hex(io, inc_path, &got_hex);
            if (!std.ascii.eqlIgnoreCase(&got_hex, exp)) {
                std.Io.Dir.cwd().deleteFile(io, inc_path) catch {};
                return error.Sha256Mismatch;
            }
            sha_verified = true;
        }
    }

    try std.Io.Dir.cwd().rename(inc_path, std.Io.Dir.cwd(), dest_path, io);
    return .{ .bytes = total_bytes, .sha256_verified = sha_verified };
}

pub fn downloadDirectUrl(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    models_dir: []const u8,
    filename_opt: ?[]const u8,
    expected_sha256_hex: ?[]const u8,
    progress_cb: ?ProgressFn,
    progress_ctx: ?*anyopaque,
) !DownloadResult {
    try validateHttpUrl(url);
    try ensureDir(io, models_dir);

    const chosen_name = blk: {
        if (filename_opt) |fnm| {
            if (fnm.len > 0) break :blk fnm;
        }
        const uri = try std.Uri.parse(url);
        var path_buf: std.Io.Writer.Allocating = .init(allocator);
        defer path_buf.deinit();
        try uri.path.formatRaw(&path_buf.writer);
        const raw_path = path_buf.written();
        const trimmed = std.mem.trimEnd(u8, raw_path, "/");
        const base = std.fs.path.basename(trimmed);
        if (base.len == 0) return error.InvalidUrl;
        break :blk try allocator.dupe(u8, base);
    };
    const free_chosen = (filename_opt == null or filename_opt.?.len == 0);
    defer if (free_chosen) allocator.free(chosen_name);

    const dest_path = try resolveSafeDestPath(allocator, models_dir, chosen_name);
    errdefer allocator.free(dest_path);

    const token = try getHfToken(allocator);
    defer if (token) |t| allocator.free(t);

    const res = try downloadFileResumable(
        allocator,
        io,
        url,
        dest_path,
        expected_sha256_hex,
        token,
        progress_cb,
        progress_ctx,
        0,
        1,
        chosen_name,
    );

    return .{
        .output_path = dest_path,
        .bytes_downloaded = res.bytes,
        .files_downloaded = 1,
        .sha256_verified = res.sha256_verified,
    };
}

fn fetchJsonBody(
    allocator: std.mem.Allocator,
    io: std.Io,
    url: []const u8,
    hf_token: ?[]const u8,
) ![]u8 {
    try validateHttpUrl(url);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var auth_header_val: ?[]u8 = null;
    defer if (auth_header_val) |v| allocator.free(v);
    if (hf_token) |tok| {
        if (tok.len > 0) {
            auth_header_val = try std.fmt.allocPrint(allocator, "Bearer {s}", .{tok});
        }
    }

    var rr: RedirectedRequest = undefined;
    try startGetFollowingRedirects(&client, url, &.{}, auth_header_val, &rr);
    defer rr.deinit();

    switch (rr.resp.head.status) {
        .ok => {},
        .unauthorized => return error.AuthenticationRequired,
        .forbidden => return error.AccessDenied,
        .not_found => return error.HttpNotFound,
        else => return error.HttpError,
    }

    var decomp_buf: []u8 = &.{};
    defer if (decomp_buf.len > 0) allocator.free(decomp_buf);
    switch (rr.resp.head.content_encoding) {
        .identity => {},
        .zstd => decomp_buf = try allocator.alloc(u8, std.compress.zstd.default_window_len),
        .deflate, .gzip => decomp_buf = try allocator.alloc(u8, std.compress.flate.max_window_len),
        .compress => return error.UnsupportedCompressionMethod,
    }

    var transfer_buf: [8192]u8 = undefined;
    var decompress: std.http.Decompress = undefined;
    const body_reader = rr.resp.readerDecompressing(&transfer_buf, &decompress, decomp_buf);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();

    _ = body_reader.streamRemaining(&aw.writer) catch |err| switch (err) {
        error.ReadFailed => return rr.resp.bodyErr() orelse error.ReadFailed,
        else => |e| return e,
    };

    return aw.toOwnedSlice();
}

fn sanitizeRepoDirName(allocator: std.mem.Allocator, repo_id: []const u8) ![]u8 {
    const out = try allocator.dupe(u8, repo_id);
    for (out) |*c| {
        if (c.* == '/') c.* = '_';
    }
    return out;
}

pub fn downloadHfRepo(
    allocator: std.mem.Allocator,
    io: std.Io,
    repo_id: []const u8,
    models_dir: []const u8,
    rev_opt: ?[]const u8,
    mode: DownloadMode,
    progress_cb: ?ProgressFn,
    progress_ctx: ?*anyopaque,
) !DownloadResult {
    try validateRepoId(repo_id);
    const rev = if (rev_opt) |r| (if (r.len > 0) r else "main") else "main";
    try validateSafeRelativePath(rev);
    try ensureDir(io, models_dir);

    const endpoint = try getHfEndpoint(allocator);
    defer allocator.free(endpoint);
    const token = try getHfToken(allocator);
    defer if (token) |t| allocator.free(t);

    // Query HF tree endpoint (returns array of {type, path, size, lfs: {oid, size}})
    const tree_url = try std.fmt.allocPrint(allocator, "{s}/api/models/{s}/tree/{s}?recursive=true", .{ endpoint, repo_id, rev });
    defer allocator.free(tree_url);

    var resolved_sha: []const u8 = rev;
    var sha_owned: ?[]u8 = null;
    defer if (sha_owned) |s| allocator.free(s);

    // Optional revision metadata check for pinned sha
    const meta_url = try std.fmt.allocPrint(allocator, "{s}/api/models/{s}/revision/{s}", .{ endpoint, repo_id, rev });
    defer allocator.free(meta_url);
    if (fetchJsonBody(allocator, io, meta_url, token)) |meta_raw| {
        defer allocator.free(meta_raw);
        if (std.json.parseFromSlice(std.json.Value, allocator, meta_raw, .{ .ignore_unknown_fields = true })) |parsed_meta| {
            defer parsed_meta.deinit();
            if (parsed_meta.value == .object) {
                if (parsed_meta.value.object.get("sha")) |sv| {
                    if (sv == .string and sv.string.len > 0) {
                        sha_owned = try allocator.dupe(u8, sv.string);
                        resolved_sha = sha_owned.?;
                    }
                }
            }
        } else |_| {}
    } else |err| switch (err) {
        error.AuthenticationRequired, error.AccessDenied => return err,
        else => {},
    }

    const tree_raw = try fetchJsonBody(allocator, io, tree_url, token);
    defer allocator.free(tree_raw);

    var parsed_tree = try std.json.parseFromSlice(std.json.Value, allocator, tree_raw, .{ .ignore_unknown_fields = true });
    defer parsed_tree.deinit();

    if (parsed_tree.value != .array) return error.InvalidHfResponse;

    const OwnedHfFile = struct {
        path: []u8,
        size: u64,
        sha256: ?[]u8,
    };
    var all_files: std.ArrayList(OwnedHfFile) = .empty;
    defer {
        for (all_files.items) |f| {
            allocator.free(f.path);
            if (f.sha256) |s| allocator.free(s);
        }
        all_files.deinit(allocator);
    }

    var has_prebuilt_weights = false;
    var has_safetensors = false;
    for (parsed_tree.value.array.items) |item| {
        if (item != .object) continue;
        const obj = item.object;
        if (obj.get("type")) |tv| {
            if (tv == .string and !std.mem.eql(u8, tv.string, "file")) continue;
        }
        const path_val = obj.get("path") orelse continue;
        if (path_val != .string) continue;
        const rel = path_val.string;
        validateSafeRelativePath(rel) catch continue;

        const sz: u64 = if (obj.get("size")) |sv| (if (sv == .integer and sv.integer >= 0) @intCast(sv.integer) else 0) else 0;
        var sha_hex: ?[]u8 = null;
        if (obj.get("lfs")) |lv| {
            if (lv == .object) {
                if (lv.object.get("oid")) |ov| {
                    if (ov == .string and ov.string.len == 64) {
                        sha_hex = try allocator.dupe(u8, ov.string);
                    }
                }
            }
        }
        if (std.mem.endsWith(u8, rel, ".xdna") or std.mem.endsWith(u8, rel, ".gguf")) has_prebuilt_weights = true;
        if (std.mem.endsWith(u8, rel, ".safetensors") and !hasExcludedPrefixOrSegment(rel)) has_safetensors = true;

        try all_files.append(allocator, .{
            .path = try allocator.dupe(u8, rel),
            .size = sz,
            .sha256 = sha_hex,
        });
    }

    const effective_mode: DownloadMode = switch (mode) {
        .auto => if (has_prebuilt_weights and !has_safetensors) .prebuilt else .safetensors,
        else => mode,
    };

    var selected: std.ArrayList(OwnedHfFile) = .empty;
    defer selected.deinit(allocator);
    for (all_files.items) |f| {
        const keep = switch (effective_mode) {
            .prebuilt => shouldIncludeHfPrebuiltFile(f.path),
            .safetensors => shouldIncludeHfSafetensorsFile(f.path),
            .auto => unreachable,
        };
        if (keep) try selected.append(allocator, f);
    }

    if (selected.items.len == 0) return error.NoMatchingFilesInRepo;

    const repo_dir_name = try sanitizeRepoDirName(allocator, repo_id);
    defer allocator.free(repo_dir_name);
    const repo_dest_dir = try resolveSafeDestPath(allocator, models_dir, repo_dir_name);
    errdefer allocator.free(repo_dest_dir);
    try ensureDir(io, repo_dest_dir);

    var total_bytes: u64 = 0;
    var all_verified = true;
    var any_sha = false;
    for (selected.items, 0..) |f, idx| {
        const file_url = try std.fmt.allocPrint(allocator, "{s}/{s}/resolve/{s}/{s}", .{ endpoint, repo_id, resolved_sha, f.path });
        defer allocator.free(file_url);
        const dest_file = try resolveSafeDestPath(allocator, repo_dest_dir, f.path);
        defer allocator.free(dest_file);

        const res = try downloadFileResumable(
            allocator,
            io,
            file_url,
            dest_file,
            f.sha256,
            token,
            progress_cb,
            progress_ctx,
            idx,
            selected.items.len,
            f.path,
        );
        total_bytes += res.bytes;
        if (f.sha256 != null) {
            any_sha = true;
            if (!res.sha256_verified) all_verified = false;
        }
    }

    return .{
        .output_path = repo_dest_dir,
        .bytes_downloaded = total_bytes,
        .files_downloaded = selected.items.len,
        .sha256_verified = any_sha and all_verified,
    };
}

pub fn downloadCatalogModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    catalog_id: []const u8,
    models_dir: []const u8,
    prefer_prebuilt: bool,
    progress_cb: ?ProgressFn,
    progress_ctx: ?*anyopaque,
) !DownloadResult {
    const entry = findCatalogEntry(catalog_id) orelse return error.UnknownCatalogModel;

    if (prefer_prebuilt) {
        if (entry.prebuilt_url) |u| {
            return downloadDirectUrl(allocator, io, u, models_dir, null, null, progress_cb, progress_ctx);
        }
        if (entry.prebuilt_repo) |repo| {
            return downloadHfRepo(allocator, io, repo, models_dir, null, .prebuilt, progress_cb, progress_ctx);
        }
    }

    if (entry.bf16_repo) |repo| {
        return downloadHfRepo(allocator, io, repo, models_dir, null, .safetensors, progress_cb, progress_ctx);
    }
    if (entry.prebuilt_repo) |repo| {
        return downloadHfRepo(allocator, io, repo, models_dir, null, .prebuilt, progress_cb, progress_ctx);
    }
    if (entry.prebuilt_url) |u| {
        return downloadDirectUrl(allocator, io, u, models_dir, null, null, progress_cb, progress_ctx);
    }
    return error.NoDownloadSourceInCatalog;
}

// =============================================================================
// Tests (Unit + Loopback HTTP Integration)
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

test "OFFICIAL_CATALOG covers all 8 TriHelix model families with valid metadata" {
    try std.testing.expectEqual(@as(usize, 8), OFFICIAL_CATALOG.len);
    const expected = [_][]const u8{
        "qwen4-35b-a3b",
        "nemotron-cascade-3-30b-a3b",
        "inkling-2-mini",
        "hy-mt3-1.8b",
        "embeddinggemma-2",
        "clef-flash",
        "ace-music-v1-flash",
        "lfm3-1.7b",
    };
    for (expected) |id| {
        const e = findCatalogEntry(id) orelse return error.MissingCatalogModel;
        try std.testing.expect(e.serve_cmd.len > 0);
        try std.testing.expect(e.default_port > 0);
        try std.testing.expect(e.notes.len > 0);
    }
    const qwen = findCatalogEntry("Qwen4-35B-A3B").?;
    try std.testing.expect(qwen.supports_npu and !qwen.supports_cpu);
    try std.testing.expectEqual(KernelKind.b4, qwen.needs_kernels);
    const ace = findCatalogEntry("ACE-Music-V1-Flash").?;
    try std.testing.expectEqualStrings("hutubros-lab/ACE-Music-V1-Flash-XDNA2", ace.prebuilt_repo.?);
}

test "path traversal, safe destination, URL scheme, and repo validation" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.PathTraversal, validateSafeRelativePath("../evil.xdna"));
    try std.testing.expectError(error.PathTraversal, validateSafeRelativePath("sub/../../evil"));
    try std.testing.expectError(error.AbsolutePathNotAllowed, validateSafeRelativePath("/etc/passwd"));
    try std.testing.expectError(error.AbsolutePathNotAllowed, validateSafeRelativePath("C:/evil.xdna"));
    try std.testing.expectError(error.InvalidPathCharacter, validateSafeRelativePath("sub\\evil.xdna"));
    try std.testing.expectError(error.EmptyPath, validateSafeRelativePath(""));

    try validateSafeRelativePath("models/test.xdna");
    const joined = try resolveSafeDestPath(a, "/tmp/trihelix_m1", "sub/model.xdna");
    defer a.free(joined);
    try std.testing.expect(std.mem.endsWith(u8, joined, "model.xdna"));

    try std.testing.expectError(error.InvalidRepoId, validateRepoId("noslash"));
    try std.testing.expectError(error.InvalidRepoId, validateRepoId("a/b/c"));
    try std.testing.expectError(error.InvalidRepoId, validateRepoId("../evil"));
    try validateRepoId("nvidia/Nemotron-Labs-Cascade-3-30B-A3B");

    try std.testing.expectError(error.UnsupportedUrlScheme, validateHttpUrl("file:///etc/passwd"));
    try std.testing.expectError(error.UnsupportedUrlScheme, validateHttpUrl("ftp://example.com/a.xdna"));
    try std.testing.expectError(error.InvalidUrl, validateHttpUrl("https://"));
    try validateHttpUrl("https://huggingface.co/model.xdna");
    try validateHttpUrl("http://127.0.0.1:8080/test.gguf");
}

test "HF Safetensors vs Prebuilt file filter skips original, onnx, flax, tf, bin, .git" {
    try std.testing.expect(shouldIncludeHfSafetensorsFile("config.json"));
    try std.testing.expect(shouldIncludeHfSafetensorsFile("tokenizer.json"));
    try std.testing.expect(shouldIncludeHfSafetensorsFile("model-00001-of-00002.safetensors"));
    try std.testing.expect(shouldIncludeHfSafetensorsFile("lm/model.safetensors"));
    try std.testing.expect(shouldIncludeHfSafetensorsFile("preprocessor_config.json"));
    try std.testing.expect(!shouldIncludeHfSafetensorsFile("original/consolidated.00.pth"));
    try std.testing.expect(!shouldIncludeHfSafetensorsFile("onnx/model.onnx"));
    try std.testing.expect(!shouldIncludeHfSafetensorsFile("flax_model.msgpack"));
    try std.testing.expect(!shouldIncludeHfSafetensorsFile("tf_model.h5"));
    try std.testing.expect(!shouldIncludeHfSafetensorsFile("pytorch_model.bin"));
    try std.testing.expect(!shouldIncludeHfSafetensorsFile(".gitattributes"));
    try std.testing.expect(!shouldIncludeHfSafetensorsFile("../escape.safetensors"));

    try std.testing.expect(shouldIncludeHfPrebuiltFile("Cascade3.xdna"));
    try std.testing.expect(shouldIncludeHfPrebuiltFile("qwen4.gguf"));
    try std.testing.expect(!shouldIncludeHfPrebuiltFile("original/model.bin"));
}

test "scanLocalModels and inspectXdnaSummary parse synthetic .xdna, .gguf, and Safetensors dir" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // 1. Write a valid synthetic .xdna file
    var wr = xfmt.XdnaWriter.init(a, xfmt.FLAG_MSE_CALIBRATED);
    defer wr.deinit();
    try wr.addKvStr("arch", "cascade3");
    try wr.addKvU32("n_layers", 2);
    const tdata: [64]u8 = @splat(0x42);
    try wr.addTensor("blk.0.attn.iron", .iron_int4_mi8, &.{ 8, 16 }, &tdata, 0.0125, 0.9985);
    const xdna_blob = try wr.serializeToSlice();
    defer a.free(xdna_blob);
    try tmp.dir.writeFile(io, .{ .sub_path = "demo.xdna", .data = xdna_blob });

    // 2. Write a synthetic .gguf file
    try tmp.dir.writeFile(io, .{ .sub_path = "demo.gguf", .data = "GGUF\x03\x00\x00\x00" });

    // 3. Write a synthetic Safetensors directory
    try tmp.dir.createDirPath(io, "org_model");
    try tmp.dir.writeFile(io, .{ .sub_path = "org_model/config.json", .data = "{\"model_type\":\"nemotron_h\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org_model/model-00001-of-00001.safetensors", .data = "STDATA" });

    // 4. Scan
    const scanned = try scanLocalModels(a, io, tmp_abs);
    defer freeLocalModels(a, scanned);
    try std.testing.expectEqual(@as(usize, 3), scanned.len);

    var found_xdna = false;
    var found_gguf = false;
    var found_st = false;
    for (scanned) |e| {
        switch (e.kind) {
            .xdna => {
                found_xdna = true;
                try std.testing.expect(e.valid);
                try std.testing.expectEqual(@as(u32, 1), e.xdna_version.?);
                try std.testing.expectEqual(@as(u32, 1), e.xdna_n_tensors.?);
                try std.testing.expectEqualStrings("cascade3", e.xdna_arch.?);
            },
            .gguf => {
                found_gguf = true;
                try std.testing.expect(e.valid);
            },
            .safetensors_dir => {
                found_st = true;
                try std.testing.expectEqualStrings("nemotron_h", e.safetensors_model_type.?);
                try std.testing.expectEqual(@as(u32, 1), e.safetensors_shards);
            },
        }
    }
    try std.testing.expect(found_xdna and found_gguf and found_st);

    // 5. Inspect .xdna summary
    const xdna_path = try std.fs.path.join(a, &.{ tmp_abs, "demo.xdna" });
    defer a.free(xdna_path);
    var summary = try inspectXdnaSummary(a, io, xdna_path);
    defer summary.deinit(a);
    try std.testing.expect(summary.checksum_ok);
    try std.testing.expect(summary.all_aligned_4k);
    try std.testing.expectEqual(@as(u32, 1), summary.n_tensors);
    try std.testing.expectEqualStrings("cascade3", summary.arch.?);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9985), summary.avg_cos, 1e-4);
}

test "loopback HTTP Range resume + SHA-256 + mock HF Safetensors selective download" {
    if (comptime !hrx.is_supported) return;
    const a = std.testing.allocator;
    var threaded = std.Io.Threaded.init(a, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // Build synthetic .xdna payload and compute its SHA-256
    var wr = xfmt.XdnaWriter.init(a, 0);
    defer wr.deinit();
    try wr.addKvStr("arch", "embeddinggemma2");
    const tbytes: [128]u8 = @splat(0xAB);
    try wr.addTensor("emb.weight", .f32, &.{ 4, 8 }, &tbytes, 0.0, 1.0);
    const xdna_bytes = try wr.serializeToSlice();
    defer a.free(xdna_bytes);

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(xdna_bytes, &digest, .{});
    var xdna_sha: [64]u8 = undefined;
    const hex_chars = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        xdna_sha[i * 2] = hex_chars[b >> 4];
        xdna_sha[i * 2 + 1] = hex_chars[b & 0x0F];
    }

    const st_bytes = "SAFETENSORS_PAYLOAD_0123456789";
    var st_dig: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st_bytes, &st_dig, .{});
    var st_sha: [64]u8 = undefined;
    for (st_dig, 0..) |b, i| {
        st_sha[i * 2] = hex_chars[b >> 4];
        st_sha[i * 2 + 1] = hex_chars[b & 0x0F];
    }

    // Start loopback HTTP server using std.Io.net
    const listen_addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var server = try listen_addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    const port = server.socket.address.getPort();

    const MockState = struct {
        server: *std.Io.net.Server,
        io: std.Io,
        xdna_bytes: []const u8,
        st_bytes: []const u8,
        st_sha: []const u8,
        saw_range: std.atomic.Value(bool) = .init(false),
        saw_auth: std.atomic.Value(bool) = .init(false),
        redirect_saw_auth: std.atomic.Value(bool) = .init(false),
        port: u16,
        stop: std.atomic.Value(bool) = .init(false),

        fn serve(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                var stream = self.server.accept(self.io) catch break;
                defer stream.close(self.io);

                var rbuf: [8192]u8 = undefined;
                var wbuf: [8192]u8 = undefined;
                var sr = stream.reader(self.io, &rbuf);
                var sw = stream.writer(self.io, &wbuf);
                var http_srv = std.http.Server.init(&sr.interface, &sw.interface);
                var req = http_srv.receiveHead() catch continue;

                var range_start: ?usize = null;
                var has_auth = false;
                var hit = req.iterateHeaders();
                while (hit.next()) |h| {
                    if (std.ascii.eqlIgnoreCase(h.name, "range")) {
                        if (std.mem.startsWith(u8, h.value, "bytes=")) {
                            const rest = h.value["bytes=".len..];
                            if (std.mem.indexOfScalar(u8, rest, '-')) |dash| {
                                range_start = std.fmt.parseInt(usize, rest[0..dash], 10) catch null;
                            }
                        }
                    } else if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                        if (std.mem.eql(u8, h.value, "Bearer hf_test_tok")) has_auth = true;
                    }
                }
                if (has_auth) self.saw_auth.store(true, .release);

                const target = req.head.target;
                if (std.mem.eql(u8, target, "/stop")) {
                    _ = req.respond("ok", .{ .keep_alive = false }) catch {};
                    break;
                } else if (std.mem.eql(u8, target, "/redir-start")) {
                    var loc_buf: [128]u8 = undefined;
                    const loc = std.fmt.bufPrint(&loc_buf, "http://localhost:{d}/redir-cdn", .{self.port}) catch unreachable;
                    _ = req.respond("", .{
                        .status = .found,
                        .keep_alive = false,
                        .extra_headers = &.{.{ .name = "location", .value = loc }},
                    }) catch {};
                } else if (std.mem.eql(u8, target, "/redir-cdn")) {
                    if (has_auth) self.redirect_saw_auth.store(true, .release);
                    _ = req.respond("GGUF\x03\x00\x00\x00", .{ .keep_alive = false }) catch {};
                } else if (std.mem.eql(u8, target, "/weights/demo.xdna")) {
                    if (range_start) |rs| {
                        self.saw_range.store(true, .release);
                        const slice = self.xdna_bytes[rs..];
                        var cr_buf: [64]u8 = undefined;
                        const cr = std.fmt.bufPrint(&cr_buf, "bytes {d}-{d}/{d}", .{ rs, self.xdna_bytes.len - 1, self.xdna_bytes.len }) catch unreachable;
                        _ = req.respond(slice, .{
                            .status = .partial_content,
                            .keep_alive = false,
                            .extra_headers = &.{.{ .name = "content-range", .value = cr }},
                        }) catch {};
                    } else {
                        _ = req.respond(self.xdna_bytes, .{ .keep_alive = false }) catch {};
                    }
                } else if (std.mem.eql(u8, target, "/gated.xdna")) {
                    _ = req.respond("unauthorized", .{ .status = .unauthorized, .keep_alive = false }) catch {};
                } else if (std.mem.eql(u8, target, "/api/models/org/demo-bf16/revision/main")) {
                    _ = req.respond("{\"sha\":\"deadbeef\"}", .{ .keep_alive = false }) catch {};
                } else if (std.mem.eql(u8, target, "/api/models/org/demo-bf16/tree/main?recursive=true")) {
                    var jbuf: [1024]u8 = undefined;
                    const body = std.fmt.bufPrint(
                        &jbuf,
                        "[{{\"type\":\"file\",\"path\":\"config.json\",\"size\":24}}," ++
                            "{{\"type\":\"file\",\"path\":\"model.safetensors\",\"size\":{d},\"lfs\":{{\"oid\":\"{s}\"}}}}," ++
                            "{{\"type\":\"file\",\"path\":\"original/ignored.pth\",\"size\":999}}," ++
                            "{{\"type\":\"file\",\"path\":\"onnx/ignored.onnx\",\"size\":999}}," ++
                            "{{\"type\":\"file\",\"path\":\"pytorch_model.bin\",\"size\":999}}]",
                        .{ self.st_bytes.len, self.st_sha },
                    ) catch unreachable;
                    _ = req.respond(body, .{ .keep_alive = false }) catch {};
                } else if (std.mem.eql(u8, target, "/org/demo-bf16/resolve/deadbeef/config.json")) {
                    _ = req.respond("{\"model_type\":\"qwen3\"}", .{ .keep_alive = false }) catch {};
                } else if (std.mem.eql(u8, target, "/org/demo-bf16/resolve/deadbeef/model.safetensors")) {
                    _ = req.respond(self.st_bytes, .{ .keep_alive = false }) catch {};
                } else {
                    _ = req.respond("not found", .{ .status = .not_found, .keep_alive = false }) catch {};
                }
            }
        }
    };

    var st = MockState{
        .server = &server,
        .io = io,
        .xdna_bytes = xdna_bytes,
        .st_bytes = st_bytes,
        .st_sha = &st_sha,
        .port = port,
    };
    const thr = try std.Thread.spawn(.{}, MockState.serve, .{&st});
    defer {
        st.stop.store(true, .release);
        var wake_client: std.http.Client = .{ .allocator = a, .io = io };
        defer wake_client.deinit();
        var stop_buf: [64]u8 = undefined;
        const stop_url = std.fmt.bufPrint(&stop_buf, "http://127.0.0.1:{d}/stop", .{port}) catch unreachable;
        _ = wake_client.fetch(.{ .location = .{ .url = stop_url }, .keep_alive = false }) catch {};
        thr.join();
    }

    // 1. Pre-populate partial .incomplete file to verify Range resume + SHA-256 + atomic rename
    const split: usize = 100;
    const inc_file = try std.fs.path.join(a, &.{ tmp_abs, "demo.xdna.incomplete" });
    defer a.free(inc_file);
    try tmp.dir.writeFile(io, .{ .sub_path = "demo.xdna.incomplete", .data = xdna_bytes[0..split] });

    const ProgCtx = struct {
        calls: usize = 0,
        last_bytes: u64 = 0,
        fn onProg(raw: ?*anyopaque, info: ProgressInfo) void {
            const p: *@This() = @ptrCast(@alignCast(raw.?));
            p.calls += 1;
            p.last_bytes = info.bytes_done;
        }
    };
    var pctx = ProgCtx{};

    const dl_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/weights/demo.xdna", .{port});
    defer a.free(dl_url);
    var dl_res = try downloadDirectUrl(a, io, dl_url, tmp_abs, "demo.xdna", &xdna_sha, ProgCtx.onProg, &pctx);
    defer dl_res.deinit(a);

    try std.testing.expect(st.saw_range.load(.acquire));
    try std.testing.expect(dl_res.sha256_verified);
    try std.testing.expectEqual(@as(u64, xdna_bytes.len), dl_res.bytes_downloaded);
    try std.testing.expect(pctx.calls >= 1);
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "demo.xdna.incomplete", .{}));

    var xsum = try inspectXdnaSummary(a, io, dl_res.output_path);
    defer xsum.deinit(a);
    try std.testing.expect(xsum.checksum_ok);

    // 2. Test 401 gated repo error
    const gated_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/gated.xdna", .{port});
    defer a.free(gated_url);
    try std.testing.expectError(
        error.AuthenticationRequired,
        downloadDirectUrl(a, io, gated_url, tmp_abs, "gated.xdna", null, null, null),
    );

    // 3. Test HF_ENDPOINT + HF_TOKEN + selective BF16 Safetensors download
    var ep_buf: [128]u8 = undefined;
    const ep_s = try std.fmt.bufPrint(ep_buf[0 .. ep_buf.len - 1], "http://127.0.0.1:{d}", .{port});
    ep_buf[ep_s.len] = 0;
    const ep_z: [*:0]const u8 = @ptrCast(&ep_buf);
    testSetEnv("HF_ENDPOINT", ep_z);
    testSetEnv("HF_TOKEN", "hf_test_tok");
    defer testSetEnv("HF_ENDPOINT", null);
    defer testSetEnv("HF_TOKEN", null);

    var hf_res = try downloadHfRepo(a, io, "org/demo-bf16", tmp_abs, null, .safetensors, null, null);
    defer hf_res.deinit(a);

    try std.testing.expect(st.saw_auth.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), hf_res.files_downloaded);
    try std.testing.expect(hf_res.sha256_verified);
    // Excluded files must NOT exist on disk
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "org_demo-bf16/original/ignored.pth", .{}));
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "org_demo-bf16/onnx/ignored.onnx", .{}));
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "org_demo-bf16/pytorch_model.bin", .{}));

    // 4. Test cross-origin 302 redirect strips Authorization header
    const redir_url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}/redir-start", .{port});
    defer a.free(redir_url);
    var redir_res = try downloadDirectUrl(a, io, redir_url, tmp_abs, "redir.gguf", null, null, null);
    defer redir_res.deinit(a);
    try std.testing.expect(!st.redirect_saw_auth.load(.acquire));
}

test "scanLocalModels skips unreadable subdirectories (AccessDenied) cleanly" {
    if (comptime !hrx.is_linux) return;
    if (std.os.linux.geteuid() == 0) return;

    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // Accessible model alongside an unreadable subdirectory
    try tmp.dir.writeFile(io, .{ .sub_path = "accessible.gguf", .data = "GGUF\x03\x00\x00\x00" });
    try tmp.dir.createDirPath(io, "locked_dir");
    try tmp.dir.writeFile(io, .{ .sub_path = "locked_dir/hidden.gguf", .data = "GGUF\x03\x00\x00\x00" });

    try tmp.dir.setFilePermissions(io, "locked_dir", .fromMode(0o000), .{});
    defer tmp.dir.setFilePermissions(io, "locked_dir", .fromMode(0o755), .{}) catch {};

    const scanned = try scanLocalModels(a, io, tmp_abs);
    defer freeLocalModels(a, scanned);
    try std.testing.expectEqual(@as(usize, 1), scanned.len);
    try std.testing.expectEqualStrings("accessible.gguf", scanned[0].name);
    try std.testing.expect(scanned[0].valid);

    const locked_abs = try std.fs.path.join(a, &.{ tmp_abs, "locked_dir" });
    defer a.free(locked_abs);
    const locked_scanned = try scanLocalModels(a, io, locked_abs);
    defer freeLocalModels(a, locked_scanned);
    try std.testing.expectEqual(@as(usize, 0), locked_scanned.len);
}
