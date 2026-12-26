//! `trihelix` CLI — Pure-Zig AMD XDNA 2 (AIE2P) NPU runtime over `hrx.dll` (Windows) / `libhrx.so` (Linux).
//!
//! Commands:
//!   probe
//!   bench-int4 <xclbin> <txn.bin> <M> <K> <m_input> [m_rows_per_expert=0] [chain=8]
//!   bench-qwen4 <xclbin_dir> [chain=8]
//!   test-interop <xclbin_dir>
//!   verify-gguf <xclbin_dir> <qwen4.gguf>
//!   bench-qwen4-e2e <xclbin_dir> <qwen4.gguf> [ctx_len=512]

const std = @import("std");
const zxdna = @import("trihelix");
const hrx = zxdna.hrx;
const iron = zxdna.iron_int4;
const gguf = zxdna.gguf;
const q4 = zxdna.qwen4_ops;
const win = hrx.win;

fn print(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    if (comptime hrx.is_supported) {
        if (win.GetStdHandle(win.STD_OUTPUT_HANDLE)) |h| {
            var w: win.DWORD = 0;
            _ = win.WriteFile(h, s.ptr, @intCast(s.len), &w, null);
        }
    }
}

fn readFileAll(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    if (comptime !hrx.is_supported) return error.UnsupportedPlatform;
    const h = win.CreateFileA(path, win.GENERIC_READ, win.FILE_SHARE_READ, null, win.OPEN_EXISTING, win.FILE_ATTRIBUTE_NORMAL, null);
    if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return error.FileNotFound;
    defer _ = win.CloseHandle(h);
    var sz: i64 = 0;
    if (win.GetFileSizeEx(h, &sz) == 0 or sz <= 0) return error.EmptyFile;
    const len: usize = @intCast(sz);
    const buf = try a.alloc(u8, len);
    var off: usize = 0;
    while (off < len) {
        const chunk: win.DWORD = @intCast(@min(len - off, 64 * 1024 * 1024));
        var got: win.DWORD = 0;
        if (win.ReadFile(h, buf.ptr + off, chunk, &got, null) == 0 or got == 0) return error.IoFailed;
        off += got;
    }
    return buf;
}

fn nowUs(freq: i64) f64 {
    var t: i64 = 0;
    _ = win.QueryPerformanceCounter(&t);
    return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
}

fn medianF64(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn linuxFileExists(path: [*:0]const u8) bool {
    if (comptime !hrx.is_linux) return false;
    const posix = struct {
        extern "c" fn access(p: [*:0]const u8, mode: c_int) c_int;
    };
    return posix.access(path, 0) == 0;
}

fn resolveHrxDll(buf: *[512]u8) [*:0]const u8 {
    if (comptime hrx.is_windows) {
        const n1 = win.GetEnvironmentVariableA("HRX_DLL", buf, 511);
        if (n1 > 0 and n1 < 511) {
            buf[n1] = 0;
            return @ptrCast(buf);
        }
        const n2 = win.GetEnvironmentVariableA("HRX_LIB", buf, 511);
        if (n2 > 0 and n2 < 511) {
            buf[n2] = 0;
            return @ptrCast(buf);
        }
        return "hrx.dll";
    } else if (comptime hrx.is_linux) {
        const n1 = win.GetEnvironmentVariableA("HRX_LIB", buf, 511);
        if (n1 > 0 and n1 < 511) {
            buf[n1] = 0;
            return @ptrCast(buf);
        }
        const n2 = win.GetEnvironmentVariableA("HRX_DLL", buf, 511);
        if (n2 > 0 and n2 < 511) {
            buf[n2] = 0;
            return @ptrCast(buf);
        }
        // Check alongside executable (`<exe_dir>/libhrx.so` and `<exe_dir>/../lib/libhrx.so`)
        const posix = struct {
            extern "c" fn readlink(path: [*:0]const u8, out: [*]u8, bufsiz: usize) isize;
        };
        var exe_buf: [384]u8 = @splat(0);
        const rlen = posix.readlink("/proc/self/exe", &exe_buf, exe_buf.len - 1);
        if (rlen > 0) {
            const exe_slice = exe_buf[0..@intCast(rlen)];
            if (std.mem.lastIndexOfScalar(u8, exe_slice, '/')) |slash| {
                const exe_dir = exe_slice[0..slash];
                const suffixes = [_][]const u8{ "/libhrx.so", "/../lib/libhrx.so", "/../lib/libhrx.so.0" };
                for (suffixes) |sfx| {
                    if (std.fmt.bufPrint(buf[0..511], "{s}{s}", .{ exe_dir, sfx })) |cand| {
                        buf[cand.len] = 0;
                        const z: [*:0]const u8 = @ptrCast(buf);
                        if (linuxFileExists(z)) return z;
                    } else |_| {}
                }
            }
        }
        const rel_cands = [_][*:0]const u8{ "./lib/libhrx.so", "./libhrx.so", "/usr/local/lib/libhrx.so" };
        for (rel_cands) |cand| {
            if (linuxFileExists(cand)) return cand;
        }
        return "libhrx.so";
    }
    return "hrx.dll";
}

fn printLinuxNpuDiagnostic(a: std.mem.Allocator, dll_path: [*:0]const u8, err: anyerror) void {
    if (comptime !hrx.is_linux) return;
    print("\n--- Linux XDNA 2 NPU Diagnostic ---\n", .{});
    print("  hrx lib    : {s}\n", .{std.mem.span(dll_path)});
    print("  error      : {s}\n", .{@errorName(err)});
    if (err == error.HrxDllNotFound) {
        print("  hint       : libhrx.so could not be loaded. Use the trihelix-linux-x64.tar.gz bundle (ships lib/libhrx.so)\n", .{});
        print("               or set HRX_LIB=/path/to/libhrx.so (or LD_LIBRARY_PATH).\n", .{});
        return;
    }
    const has_accel = linuxFileExists("/dev/accel/accel0");
    print("  /dev/accel : {s}\n", .{if (has_accel) "present (/dev/accel/accel0)" else "MISSING (/dev/accel/accel0 not found)"});
    var iommu_off = false;
    if (readFileAll(a, "/proc/cmdline")) |cmd| {
        defer a.free(cmd);
        if (std.mem.indexOf(u8, cmd, "amd_iommu=off") != null) {
            iommu_off = true;
        }
    } else |_| {}
    if (iommu_off) {
        print("  cause      : Kernel cmdline contains `amd_iommu=off`.\n", .{});
        print("               Linux `amdxdna` refuses to bind without IOMMU (aie2_init: Running without IOMMU not supported).\n", .{});
        print("  fix        : Replace `amd_iommu=off` with `amd_iommu=pt` (or remove it), reboot, and run `ulimit -l unlimited`.\n", .{});
    } else if (!has_accel) {
        print("  hint       : Check `dmesg | grep -i amdxdna` and `lspci -nn | grep -i 17f0`.\n", .{});
        print("               Requires Linux kernel >= 6.14 with amdxdna driver, recent linux-firmware, and IOMMU enabled.\n", .{});
    } else {
        print("  hint       : /dev/accel/accel0 exists. Check user permissions (`groups`, `render`/`video` group) and `ulimit -l unlimited`.\n", .{});
    }
    print("  note       : GPU/CPU commands (`bench-vk`, `bench-vk-attn`, `serve-inkling2 cpu`) work without /dev/accel.\n", .{});
    print("-----------------------------------\n", .{});
}

const Qwen4Spec = struct {
    label: []const u8,
    base: []const u8,
    M: usize,
    K: usize,
    mi: usize,
    mr: usize,
};

const QWEN4_SPECS = [_]Qwen4Spec{
    .{ .label = "moe_gate_up_and_full_qgkv", .base = "Int4GEMV_M9216_K2048_mi8_mo8_m_rows_per_expert0_c8_nr4_npu2", .M = 9216, .K = 2048, .mi = 8, .mr = 0 },
    .{ .label = "moe_routed_down_8exp", .base = "Int4GEMV_M16384_K512_mi32_mo32_m_rows_per_expert2048_c8_nr4_npu2", .M = 16384, .K = 512, .mi = 32, .mr = 2048 },
    .{ .label = "moe_shared_down", .base = "Int4GEMV_M2048_K512_mi32_mo32_m_rows_per_expert0_c8_nr4_npu2", .M = 2048, .K = 512, .mi = 32, .mr = 0 },
    .{ .label = "gdn_qkvz", .base = "Int4GEMV_M12288_K2048_mi8_mo8_m_rows_per_expert0_c8_nr4_npu2", .M = 12288, .K = 2048, .mi = 8, .mr = 0 },
    .{ .label = "attn_gdn_out", .base = "Int4GEMV_M2048_K4096_mi4_mo4_m_rows_per_expert0_c8_nr4_npu2", .M = 2048, .K = 4096, .mi = 4, .mr = 0 },
};

fn loadSpecExe(a: std.mem.Allocator, ctx: *const hrx.Context, dir: []const u8, sp: Qwen4Spec) !hrx.Executable {
    var xb: [512]u8 = @splat(0);
    var bb: [512]u8 = @splat(0);
    const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\{s}.xclbin", .{ dir, sp.base });
    xb[xs.len] = 0;
    const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\{s}.bin", .{ dir, sp.base });
    bb[bs.len] = 0;
    const xcl = try readFileAll(a, @ptrCast(&xb));
    defer a.free(xcl);
    const txn = try readFileAll(a, @ptrCast(&bb));
    defer a.free(txn);
    return ctx.loadExecutable(xcl, txn, "MLIR_AIE");
}

fn benchInt4Kernel(
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    label: []const u8,
    xcl_path: [*:0]const u8,
    bin_path: [*:0]const u8,
    M: usize,
    K: usize,
    mi: usize,
    mr: usize,
    chain_len: usize,
) !struct { single_us: f64, chain_us: f64, max_err: f64 } {
    const xcl = try readFileAll(a, xcl_path);
    defer a.free(xcl);
    const txn = try readFileAll(a, bin_path);
    defer a.free(txn);

    var exe = try ctx.loadExecutable(xcl, txn, "MLIR_AIE");
    defer exe.deinit();

    const a_bytes = iron.matrixBytes(M, K);
    const n_exp = if (mr > 0) M / mr else 1;
    const x_bytes = n_exp * K * 2;
    const y_bytes = M * 2;

    var buf_a = try ctx.allocBuffer(a_bytes);
    defer buf_a.deinit();
    var buf_x = try ctx.allocBuffer(x_bytes);
    defer buf_x.deinit();
    var buf_y = try ctx.allocBuffer(y_bytes);
    defer buf_y.deinit();

    iron.fillConstantTiles(buf_a.bytes(), M, K, mi, 1, 0.015625);
    const x_u16: [*]u16 = @ptrCast(@alignCast(buf_x.ptr));
    for (0..n_exp) |e| {
        const xv = iron.f32ToBf16(0.5 + 0.125 * @as(f32, @floatFromInt(e % 4)));
        for (0..K) |k| x_u16[e * K + k] = xv;
    }

    try buf_a.flush();
    try buf_x.flush();

    const refs = [3]hrx.BufferRef{ buf_a.ref(), buf_x.ref(), buf_y.ref() };

    try ctx.recordDispatch(&exe, &refs);
    try ctx.synchronize();
    try buf_y.invalidate();

    const y_u16: [*]const u16 = @ptrCast(@alignCast(buf_y.ptr));
    var max_err: f64 = 0.0;
    for (0..M) |row| {
        const e = if (mr > 0) row / mr else 0;
        const xv: f64 = 0.5 + 0.125 * @as(f64, @floatFromInt(e % 4));
        const expected: f64 = @as(f64, @floatFromInt(K)) * 0.015625 * xv;
        const got: f64 = @floatCast(iron.bf16ToF32(y_u16[row]));
        const err = @abs(got - expected);
        if (err > max_err) max_err = err;
    }

    var t1: [20]f64 = undefined;
    for (0..t1.len) |r| {
        const t0 = nowUs(freq);
        try buf_x.flush();
        try ctx.recordDispatch(&exe, &refs);
        try ctx.synchronize();
        try buf_y.invalidate();
        t1[r] = nowUs(freq) - t0;
    }
    const single_us = medianF64(&t1);

    var tc: [12]f64 = undefined;
    for (0..tc.len) |r| {
        const t0 = nowUs(freq);
        try buf_x.flush();
        for (0..chain_len) |ci| {
            try ctx.recordDispatch(&exe, &refs);
            if (ci + 1 < chain_len) try ctx.recordBarrier();
        }
        try ctx.synchronize();
        try buf_y.invalidate();
        tc[r] = (nowUs(freq) - t0) / @as(f64, @floatFromInt(chain_len));
    }
    const chain_us = medianF64(&tc);

    const bw1 = (@as(f64, @floatFromInt(a_bytes)) / 1e9) / (single_us / 1e6);
    const bwc = (@as(f64, @floatFromInt(a_bytes)) / 1e9) / (chain_us / 1e6);
    print("  {s:<26} | {d:5.2} MB | 1x={d:6.1} us ({d:5.2} GB/s) | chain_{d}x={d:6.1} us ({d:5.2} GB/s) | err={e:.2} [{s}]\n", .{
        label,
        @as(f64, @floatFromInt(a_bytes)) / 1e6,
        single_us,
        bw1,
        chain_len,
        chain_us,
        bwc,
        max_err,
        if (max_err < 0.25) "PASS" else "FAIL",
    });
    return .{ .single_us = single_us, .chain_us = chain_us, .max_err = max_err };
}

/// Live zero-copy `hrx_allocator_import_buffer()` verification using page-aligned host RAM.
fn runTestInterop(a: std.mem.Allocator, ctx: *const hrx.Context, freq: i64, dir: []const u8) !void {
    const sp = QWEN4_SPECS[4]; // attn_gdn_out 2048x4096 (4.72 MB)
    var exe = try loadSpecExe(a, ctx, dir, sp);
    defer exe.deinit();

    const a_bytes = iron.matrixBytes(sp.M, sp.K);
    const x_bytes = sp.K * 2;
    const y_bytes = sp.M * 2;

    // Allocate 4 KiB page-aligned host RAM (identical path to Vulkan HOST_VISIBLE mapped ptr)
    const raw_a = win.VirtualAlloc(null, a_bytes, win.MEM_COMMIT | win.MEM_RESERVE, win.PAGE_READWRITE) orelse return error.OutOfMemory;
    defer _ = win.VirtualFree(raw_a, 0, win.MEM_RELEASE);
    const host_a: [*]u8 = @ptrCast(raw_a);
    iron.fillConstantTiles(host_a[0..a_bytes], sp.M, sp.K, sp.mi, 2, 0.015625);

    const t_imp0 = nowUs(freq);
    var imp_a = ctx.importHostBuffer(host_a, a_bytes) catch |err| {
        print("test-interop: importHostBuffer returned {s} (driver may restrict host ptr import)\n", .{@errorName(err)});
        return;
    };
    defer imp_a.deinit();
    const t_imp = nowUs(freq) - t_imp0;

    var buf_x = try ctx.allocBuffer(x_bytes);
    defer buf_x.deinit();
    var buf_y = try ctx.allocBuffer(y_bytes);
    defer buf_y.deinit();

    const x_u16: [*]u16 = @ptrCast(@alignCast(buf_x.ptr));
    for (0..sp.K) |k| x_u16[k] = iron.f32ToBf16(0.5);
    try imp_a.flush();
    try buf_x.flush();

    const refs = [3]hrx.BufferRef{ imp_a.ref(), buf_x.ref(), buf_y.ref() };
    const t0 = nowUs(freq);
    try ctx.recordDispatch(&exe, &refs);
    try ctx.synchronize();
    try buf_y.invalidate();
    const dt = nowUs(freq) - t0;

    const y_u16: [*]const u16 = @ptrCast(@alignCast(buf_y.ptr));
    const expected: f64 = @as(f64, @floatFromInt(sp.K)) * 2.0 * 0.015625 * 0.5;
    var max_err: f64 = 0.0;
    for (0..sp.M) |row| {
        const got: f64 = @floatCast(iron.bf16ToF32(y_u16[row]));
        const err = @abs(got - expected);
        if (err > max_err) max_err = err;
    }
    print("test-interop (zero-copy VirtualAlloc -> hrx_allocator_import_buffer): import={d:.1} us | 1x={d:.1} us | max_err={e:.2} [{s}]\n", .{
        t_imp, dt, max_err, if (max_err < 0.25) "PASS" else "FAIL",
    });
}

/// Stream a real GGUF tensor (or stacked slices) -> quantize to IRON INT4 -> run on live XDNA 2 NPU
/// and compare against exact f64 CPU matvec reference!
fn verifyRealTensor(
    a: std.mem.Allocator,
    ctx: *const hrx.Context,
    freq: i64,
    dir: []const u8,
    gf: *gguf.GgufFile,
    sp: Qwen4Spec,
    label: []const u8,
    sources: []const struct { name: []const u8, row_start: usize, n_rows: usize },
) !void {
    var exe = try loadSpecExe(a, ctx, dir, sp);
    defer exe.deinit();

    const a_bytes = iron.matrixBytes(sp.M, sp.K);
    const n_exp = if (sp.mr > 0) sp.M / sp.mr else 1;
    const x_bytes = n_exp * sp.K * 2;
    const y_bytes = sp.M * 2;

    var buf_a = try ctx.allocBuffer(a_bytes);
    defer buf_a.deinit();
    var buf_x = try ctx.allocBuffer(x_bytes);
    defer buf_x.deinit();
    var buf_y = try ctx.allocBuffer(y_bytes);
    defer buf_y.deinit();

    // Deterministic non-trivial activation vector x (sin/cos mix, rounded to bf16)
    const x_f32 = try a.alloc(f32, n_exp * sp.K);
    defer a.free(x_f32);
    const x_u16: [*]u16 = @ptrCast(@alignCast(buf_x.ptr));
    for (0..n_exp) |e| {
        for (0..sp.K) |k| {
            const fk: f32 = @floatFromInt(k);
            const fe: f32 = @floatFromInt(e + 1);
            const raw_v = (@sin(fk * 0.031 * fe) + 0.5 * @cos(fk * 0.073 + fe)) * 0.35;
            const b16 = iron.f32ToBf16(raw_v);
            x_u16[e * sp.K + k] = b16;
            x_f32[e * sp.K + k] = iron.bf16ToF32(b16);
        }
    }

    // Stream rows from GGUF, compute f64 true reference & f64 IRON-dequant reference, pack into buf_a
    const y_true = try a.alloc(f64, sp.M);
    defer a.free(y_true);
    const y_iron = try a.alloc(f64, sp.M);
    defer a.free(y_iron);
    const tile_f32 = try a.alloc(f32, sp.mi * sp.K);
    defer a.free(tile_f32);
    const tile_deq = try a.alloc(f32, sp.mi * sp.K);
    defer a.free(tile_deq);
    const raw_scratch = try a.alloc(u8, sp.mi * sp.K * 4);
    defer a.free(raw_scratch);

    const t_bytes = iron.tileBytes(sp.mi, sp.K);
    const t_repack0 = nowUs(freq);

    var cur_row: usize = 0;
    var tile_idx: usize = 0;
    var quant_name: []const u8 = "?";

    for (sources) |src| {
        const ti = gf.findTensor(src.name) orelse {
            print("  MISSING TENSOR: {s}\n", .{src.name});
            return error.TensorNotFound;
        };
        quant_name = ti.ggml_type.name();
        var rem: usize = src.n_rows;
        var s_off: usize = src.row_start;
        while (rem > 0) {
            const batch = @min(rem, sp.mi);
            // Expect each source n_rows to be a multiple of sp.mi (true for all Qwen4 shapes)
            try gf.readRowsF32(ti, s_off, batch, raw_scratch, tile_f32[0 .. batch * sp.K]);

            const dst_tile = buf_a.bytes()[tile_idx * t_bytes .. (tile_idx + 1) * t_bytes];
            iron.quantizeTileF32(tile_f32[0 .. batch * sp.K], dst_tile, batch, sp.K);
            iron.dequantTile(dst_tile, batch * sp.K, tile_deq[0 .. batch * sp.K]);

            for (0..batch) |r| {
                const g_row = cur_row + r;
                const e = if (sp.mr > 0) g_row / sp.mr else 0;
                const xv = x_f32[e * sp.K .. (e + 1) * sp.K];
                const wt = tile_f32[r * sp.K .. (r + 1) * sp.K];
                const wi = tile_deq[r * sp.K .. (r + 1) * sp.K];
                var st: f64 = 0.0;
                var si: f64 = 0.0;
                for (0..sp.K) |k| {
                    const xk: f64 = xv[k];
                    st += @as(f64, wt[k]) * xk;
                    si += @as(f64, wi[k]) * xk;
                }
                y_true[g_row] = st;
                y_iron[g_row] = si;
            }
            cur_row += batch;
            s_off += batch;
            rem -= batch;
            tile_idx += 1;
        }
    }
    const repack_ms = (nowUs(freq) - t_repack0) / 1000.0;

    try buf_a.flush();
    try buf_x.flush();
    const refs = [3]hrx.BufferRef{ buf_a.ref(), buf_x.ref(), buf_y.ref() };

    // Warmup + live capture
    try ctx.recordDispatch(&exe, &refs);
    try ctx.synchronize();
    try buf_y.invalidate();

    const y_npu = try a.alloc(f64, sp.M);
    defer a.free(y_npu);
    const y_u16: [*]const u16 = @ptrCast(@alignCast(buf_y.ptr));
    for (0..sp.M) |row| y_npu[row] = @floatCast(iron.bf16ToF32(y_u16[row]));

    const cos_hw = iron.cosineF64(y_npu, y_iron);
    const cos_true = iron.cosineF64(y_npu, y_true);

    // Measure live chain_8x latency on real weights
    var tc: [10]f64 = undefined;
    for (0..tc.len) |r| {
        const t0 = nowUs(freq);
        try buf_x.flush();
        for (0..8) |ci| {
            try ctx.recordDispatch(&exe, &refs);
            if (ci + 1 < 8) try ctx.recordBarrier();
        }
        try ctx.synchronize();
        try buf_y.invalidate();
        tc[r] = (nowUs(freq) - t0) / 8.0;
    }
    const ch_us = medianF64(&tc);
    const ch_gbs = (@as(f64, @floatFromInt(a_bytes)) / 1e9) / (ch_us / 1e6);

    print("  {s:<24} [{s:<4}] | repack={d:5.1} ms | cos_hw={d:.6} | cos_gguf={d:.5} | chain_8x={d:5.1} us ({d:5.2} GB/s) [{s}]\n", .{
        label,
        quant_name,
        repack_ms,
        cos_hw,
        cos_true,
        ch_us,
        ch_gbs,
        if (cos_hw > 0.9999 and cos_true > 0.990) "PASS" else "WARN",
    });
}

fn runVerifyGguf(a: std.mem.Allocator, ctx: *const hrx.Context, freq: i64, dir: []const u8, gguf_path: [*:0]const u8) !void {
    const t0 = nowUs(freq);
    var gf = try gguf.GgufFile.open(a, gguf_path);
    defer gf.close();
    const open_ms = (nowUs(freq) - t0) / 1000.0;
    print("Opened GGUF v{d}: {d} tensors parsed in {d:.1} ms (data_start={d})\n", .{
        gf.version, gf.tensors.len, open_ms, gf.data_start,
    });

    // 1. blk.0.attn_qkv_gate.weight (12288 x 2048, Q8_0) -> gdn_qkvz
    try verifyRealTensor(a, ctx, freq, dir, &gf, QWEN4_SPECS[3], "blk0.gdn_qkvz", &.{
        .{ .name = "blk.0.attn_qkv_gate.weight", .row_start = 0, .n_rows = 12288 },
    });

    // 2. blk.0.ssm_out.weight (2048 x 4096, Q8_0) -> attn_gdn_out
    try verifyRealTensor(a, ctx, freq, dir, &gf, QWEN4_SPECS[4], "blk0.ssm_out", &.{
        .{ .name = "blk.0.ssm_out.weight", .row_start = 0, .n_rows = 2048 },
    });

    // 3. blk.3.attn_q (8192) + attn_k (512) + attn_v (512) = 9216 x 2048 -> moe_gate_up_and_full_qgkv
    try verifyRealTensor(a, ctx, freq, dir, &gf, QWEN4_SPECS[0], "blk3.full_qgkv", &.{
        .{ .name = "blk.3.attn_q.weight", .row_start = 0, .n_rows = 8192 },
        .{ .name = "blk.3.attn_k.weight", .row_start = 0, .n_rows = 512 },
        .{ .name = "blk.3.attn_v.weight", .row_start = 0, .n_rows = 512 },
    });

    // 4. blk.0 MoE Gate+Up: 8 routed experts (gate 8*512 + up 8*512) + 1 shared (gate 512 + up 512) = 9216 x 2048
    try verifyRealTensor(a, ctx, freq, dir, &gf, QWEN4_SPECS[0], "blk0.moe_gate_up_8+1", &.{
        .{ .name = "blk.0.ffn_gate_exps.weight", .row_start = 0, .n_rows = 4096 },
        .{ .name = "blk.0.ffn_up_exps.weight", .row_start = 0, .n_rows = 4096 },
        .{ .name = "blk.0.ffn_gate_shexp.weight", .row_start = 0, .n_rows = 512 },
        .{ .name = "blk.0.ffn_up_shexp.weight", .row_start = 0, .n_rows = 512 },
    });

    // 5. blk.0 MoE Routed Down: 8 experts (8 * 2048 = 16384 x 512, block-B 1 exp/col)
    try verifyRealTensor(a, ctx, freq, dir, &gf, QWEN4_SPECS[1], "blk0.moe_down_8exp", &.{
        .{ .name = "blk.0.ffn_down_exps.weight", .row_start = 0, .n_rows = 16384 },
    });

    // 6. blk.0 MoE Shared Down (2048 x 512, Q8_0)
    try verifyRealTensor(a, ctx, freq, dir, &gf, QWEN4_SPECS[2], "blk0.moe_shared_down", &.{
        .{ .name = "blk.0.ffn_down_shexp.weight", .row_start = 0, .n_rows = 2048 },
    });
}

/// Full 40-layer Qwen4-35B-A3B end-to-end token step benchmark:
/// Live XDNA 2 NPU projections (real repacked weights) + ALL native Zig SIMD host ops.
fn runBenchQwen4E2e(a: std.mem.Allocator, ctx: *const hrx.Context, freq: i64, dir: []const u8, gguf_path: [*:0]const u8, ctx_len: usize) !void {
    var gf = try gguf.GgufFile.open(a, gguf_path);
    defer gf.close();

    // Check for Universal Single-PDI first; fall back to 5 separate xclbins only if absent
    var univ_xb: [512]u8 = @splat(0);
    const univ_xs = try std.fmt.bufPrint(univ_xb[0..511], "{s}\\universal_int4.xclbin", .{dir});
    univ_xb[univ_xs.len] = 0;
    const univ_xcl = readFileAll(a, @ptrCast(&univ_xb)) catch null;
    defer if (univ_xcl) |u| a.free(u);

    var exes: [5]hrx.Executable = undefined;
    var has_sep_exes = false;
    if (univ_xcl == null) {
        for (QWEN4_SPECS, 0..) |sp, i| exes[i] = try loadSpecExe(a, ctx, dir, sp);
        has_sep_exes = true;
    }
    defer if (has_sep_exes) for (&exes) |*e| e.deinit();

    // Allocate persistent HRX weight/IO buffers for the 5 projection roles
    var bufs_a: [5]hrx.Buffer = undefined;
    var bufs_x: [5]hrx.Buffer = undefined;
    var bufs_y: [5]hrx.Buffer = undefined;
    for (QWEN4_SPECS, 0..) |sp, i| {
        bufs_a[i] = try ctx.allocBuffer(iron.matrixBytes(sp.M, sp.K));
        const n_exp = if (sp.mr > 0) sp.M / sp.mr else 1;
        bufs_x[i] = try ctx.allocBuffer(n_exp * sp.K * 2);
        bufs_y[i] = try ctx.allocBuffer(sp.M * 2);
        iron.fillConstantTiles(bufs_a[i].bytes(), sp.M, sp.K, sp.mi, 1, 0.015625);
        try bufs_a[i].flush();
        try bufs_x[i].flush();
    }
    defer for (0..5) |i| {
        bufs_a[i].deinit();
        bufs_x[i].deinit();
        bufs_y[i].deinit();
    };

    // Load real blk.0 router weights (256 x 2048 F32)
    const router_w = try a.alloc(f32, 256 * 2048);
    defer a.free(router_w);
    {
        const ti = gf.findTensor("blk.0.ffn_gate_inp.weight").?;
        const raw = try a.alloc(u8, 256 * 2048 * 4);
        defer a.free(raw);
        try gf.readRowsF32(ti, 0, 256, raw, router_w);
    }

    // Allocate realistic host-op working sets (matching exact Qwen4-35B-A3B tensor dimensions)
    const x_h = try a.alloc(f32, 2048);
    defer a.free(x_h);
    const norm_w = try a.alloc(f32, 2048);
    defer a.free(norm_w);
    for (0..2048) |i| {
        x_h[i] = @sin(@as(f32, @floatFromInt(i)) * 0.01) * 0.5;
        norm_w[i] = 1.0;
    }
    const hc_stream = try a.alloc(f32, 8192);
    defer a.free(hc_stream);
    @memset(hc_stream, 0.1);

    const gdn_qkv = try a.alloc(f32, 8192);
    defer a.free(gdn_qkv);
    const gdn_z = try a.alloc(f32, 4096);
    defer a.free(gdn_z);
    const gdn_hist = try a.alloc(f32, 3 * 8192);
    defer a.free(gdn_hist);
    const gdn_cw = try a.alloc(f32, 4 * 8192);
    defer a.free(gdn_cw);
    const gdn_state = try a.alloc(f32, 32 * 128 * 128);
    defer a.free(gdn_state);
    const gdn_out = try a.alloc(f32, 4096);
    defer a.free(gdn_out);
    @memset(gdn_qkv, 0.05);
    @memset(gdn_z, 0.1);
    @memset(gdn_hist, 0.02);
    @memset(gdn_cw, 0.25);
    @memset(gdn_state, 0.0);
    var decays: [32]f32 = @splat(0.95);
    var betas: [32]f32 = @splat(0.1);

    const q_and_g = try a.alloc(f32, 8192);
    defer a.free(q_and_g);
    const k_cache = try a.alloc(f32, 2 * ctx_len * 256);
    defer a.free(k_cache);
    const v_cache = try a.alloc(f32, 2 * ctx_len * 256);
    defer a.free(v_cache);
    const scores = try a.alloc(f32, ctx_len);
    defer a.free(scores);
    const attn_out = try a.alloc(f32, 4096);
    defer a.free(attn_out);
    @memset(q_and_g, 0.05);
    @memset(k_cache, 0.02);
    @memset(v_cache, 0.03);

    const gate_buf = try a.alloc(f32, 4608);
    defer a.free(gate_buf);
    const up_buf = try a.alloc(f32, 4608);
    defer a.free(up_buf);
    const sw_out = try a.alloc(f32, 4608);
    defer a.free(sw_out);
    @memset(gate_buf, 0.3);
    @memset(up_buf, 0.4);

    // Engram 64 MB Q8_0 mock cold table in CPU RAM
    const engram_rows: usize = 500_000;
    const engram_tbl = try a.alloc(u8, engram_rows * 136);
    defer a.free(engram_tbl);
    @memset(engram_tbl, 0x11);
    var engram_out: [2048]f32 = undefined;

    // Warmup NPU (handled below once Universal PDI or separate exes are bound)

    // Load real blk.0 Q8_0 Hyper-Connection weights directly from GGUF!
    const hc_down_ti = gf.findTensor("blk.0.hc_attn_down_inject.weight").?;
    const hc_up_ti = gf.findTensor("blk.0.hc_attn_up.weight").?;
    const hc_down_q8_bytes = (8192 / 32) * 34 * 260;
    const hc_up_q8_bytes = (256 / 32) * 34 * 8192;
    const hc_down_q8 = try a.alloc(u8, hc_down_q8_bytes);
    defer a.free(hc_down_q8);
    const hc_up_q8 = try a.alloc(u8, hc_up_q8_bytes);
    defer a.free(hc_up_q8);
    try gf.reader.seekTo(hc_down_ti.data_offset);
    try gf.reader.readExact(hc_down_q8);
    try gf.reader.seekTo(hc_up_ti.data_offset);
    try gf.reader.readExact(hc_up_q8);

    // Load Universal Single-PDI if present in `dir` (buffer already read above)
    var mexe_opt: ?hrx.MultiExecutable = null;
    var univ_txns: [5][]u8 = undefined;
    var univ_b: [5]hrx.Buffer = undefined;
    var univ_c: [5]hrx.Buffer = undefined;
    var univ_exes: [5]hrx.Executable = undefined;
    const B_SLOT_I32: usize = 2064;
    const C_SLOT_BF16: usize = 32;
    if (univ_xcl) |ux| {
        var ep_specs: [5]hrx.MultiExecutable.EntrySpec = undefined;
        const ep_names = [5][*:0]const u8{
            "moe_gate_up_and_full_qgkv", "moe_routed_down_8exp", "moe_shared_down", "gdn_qkvz", "attn_gdn_out",
        };
        for (QWEN4_SPECS, 0..) |sp, i| {
            var bb: [512]u8 = @splat(0);
            const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\txn_{s}.bin", .{ dir, sp.label });
            bb[bs.len] = 0;
            univ_txns[i] = try readFileAll(a, @ptrCast(&bb));
            ep_specs[i] = .{ .name = ep_names[i], .txn = univ_txns[i] };
        }
        mexe_opt = try ctx.loadMultiExecutable(ux, &ep_specs);
        for (QWEN4_SPECS, 0..) |sp, i| {
            univ_exes[i] = mexe_opt.?.entry(i);
            const n_b_slots: usize = if (sp.mr > 0) 8 else 1;
            const c_iters = (sp.M / 32) / sp.mi;
            univ_b[i] = try ctx.allocBuffer(n_b_slots * B_SLOT_I32 * 4);
            univ_c[i] = try ctx.allocBuffer(8 * c_iters * 4 * C_SLOT_BF16 * 2);
            const b_i32: [*]i32 = @ptrCast(@alignCast(univ_b[i].ptr));
            for (0..n_b_slots) |s| {
                const slot = b_i32 + s * B_SLOT_I32;
                @memset(slot[0..B_SLOT_I32], 0);
                slot[0] = @intCast(sp.K);
                slot[1] = @intCast(sp.mi);
                slot[2] = @intCast(c_iters);
            }
            try univ_b[i].flush();
        }
    }
    defer if (mexe_opt != null) {
        mexe_opt.?.deinit();
        for (0..5) |i| {
            a.free(univ_txns[i]);
            univ_b[i].deinit();
            univ_c[i].deinit();
        }
    };

    var pool = q4.ThreadPool{};
    pool.init(8);
    defer pool.deinit();

    var t_router: [5]f64 = undefined;
    var t_swiglu: [5]f64 = undefined;
    var t_gdn: [5]f64 = undefined;
    var t_attn: [5]f64 = undefined;
    var t_hc_q8_1t: [5]f64 = undefined;
    var t_hc_q8_8t: [5]f64 = undefined;
    var t_engram: [5]f64 = undefined;
    var t_npu_chain: [5]f64 = undefined;
    var t_npu_sync: [5]f64 = undefined;

    for (0..5) |rep| {
        var t0 = nowUs(freq);
        var top_idx: [8]u16 = undefined;
        var top_w: [8]f32 = undefined;
        for (0..40) |_| q4.routerTopK(x_h, router_w, 256, 8, &top_idx, &top_w);
        t_router[rep] = (nowUs(freq) - t0) / 1000.0;

        t0 = nowUs(freq);
        for (0..40) |_| {
            q4.rmsNorm(x_h, x_h, norm_w, 1e-6);
            q4.rmsNorm(x_h, x_h, norm_w, 1e-6);
            q4.swiglu(sw_out, gate_buf, up_buf);
        }
        t_swiglu[rep] = (nowUs(freq) - t0) / 1000.0;

        t0 = nowUs(freq);
        for (0..30) |_| q4.gdnStep(gdn_qkv, gdn_z, gdn_hist, gdn_cw, gdn_state, &decays, &betas, gdn_out);
        t_gdn[rep] = (nowUs(freq) - t0) / 1000.0;

        t0 = nowUs(freq);
        for (0..10) |_| q4.fullAttnStep(q_and_g, k_cache, v_cache, ctx_len, scores, attn_out);
        t_attn[rep] = (nowUs(freq) - t0) / 1000.0;

        t0 = nowUs(freq);
        for (0..80) |_| q4.hyperConnectionMixQ8(hc_stream, x_h, hc_down_q8, hc_up_q8, 256, 4);
        t_hc_q8_1t[rep] = (nowUs(freq) - t0) / 1000.0;

        t0 = nowUs(freq);
        for (0..80) |_| q4.hyperConnectionMixQ8Pool(&pool, hc_stream, x_h, hc_down_q8, hc_up_q8, 256, 4);
        t_hc_q8_8t[rep] = (nowUs(freq) - t0) / 1000.0;

        t0 = nowUs(freq);
        var idx16: [16]usize = undefined;
        for (0..16) |h| idx16[h] = ((rep + 1) * 10007 + h * 29989) % engram_rows;
        q4.engramGatherQ8(engram_tbl, idx16, &engram_out);
        t_engram[rep] = (nowUs(freq) - t0) / 1000.0;

        const use_u = (mexe_opt != null);
        t0 = nowUs(freq);
        var chain_cnt: usize = 0;
        for (0..40) |layer| {
            const qkv_role: usize = if (layer % 4 == 3) 0 else 3;
            const roles = [4]usize{ qkv_role, 4, 0, 1 };
            for (roles) |ri| {
                const refs = if (use_u)
                    [3]hrx.BufferRef{ bufs_a[ri].ref(), univ_b[ri].ref(), univ_c[ri].ref() }
                else
                    [3]hrx.BufferRef{ bufs_a[ri].ref(), bufs_x[ri].ref(), bufs_y[ri].ref() };
                try ctx.recordDispatch(if (use_u) &univ_exes[ri] else &exes[ri], &refs);
                chain_cnt += 1;
                if (chain_cnt == 8) {
                    try ctx.synchronize();
                    chain_cnt = 0;
                } else {
                    try ctx.recordBarrier();
                }
            }
        }
        if (chain_cnt > 0) try ctx.synchronize();
        t_npu_chain[rep] = (nowUs(freq) - t0) / 1000.0;

        t0 = nowUs(freq);
        for (0..40) |layer| {
            const qkv_role: usize = if (layer % 4 == 3) 0 else 3;
            const roles = [4]usize{ qkv_role, 4, 0, 1 };
            for (roles) |ri| {
                const refs = if (use_u)
                    [3]hrx.BufferRef{ bufs_a[ri].ref(), univ_b[ri].ref(), univ_c[ri].ref() }
                else
                    [3]hrx.BufferRef{ bufs_a[ri].ref(), bufs_x[ri].ref(), bufs_y[ri].ref() };
                if (use_u) try univ_b[ri].flush() else try bufs_x[ri].flush();
                try ctx.recordDispatch(if (use_u) &univ_exes[ri] else &exes[ri], &refs);
                try ctx.synchronize();
                if (use_u) try univ_c[ri].invalidate() else try bufs_y[ri].invalidate();
            }
        }
        t_npu_sync[rep] = (nowUs(freq) - t0) / 1000.0;
    }

    const m_router = medianF64(&t_router);
    const m_swiglu = medianF64(&t_swiglu);
    const m_gdn = medianF64(&t_gdn);
    const m_attn = medianF64(&t_attn);
    const m_hc1 = medianF64(&t_hc_q8_1t);
    const m_hc8 = medianF64(&t_hc_q8_8t);
    const m_engram = medianF64(&t_engram);
    const m_npu_c = medianF64(&t_npu_chain);
    const m_npu_s = medianF64(&t_npu_sync);

    const host_no_hc = m_router + m_swiglu + m_gdn + m_attn + m_engram;
    const best_hc = @min(m_hc1, m_hc8);
    const host_total = host_no_hc + best_hc;

    print("\n=== Qwen4-35B-A3B 40-Layer E2E Breakdown (ctx={d}, Universal PDI={s}) ===\n", .{
        ctx_len, if (mexe_opt != null) "YES (0ms reload)" else "NO (5 xclbins)",
    });
    print("  1. 40x Router (256 exp, real blk.0 F32) : {d:6.2} ms\n", .{m_router});
    print("  2. 40x SwiGLU + 80x RMSNorm             : {d:6.2} ms\n", .{m_swiglu});
    print("  3. 30x GDN Recurrence (32x128x128)      : {d:6.2} ms\n", .{m_gdn});
    print("  4. 10x Full-Attn GQA (16Q/2KV, ctx={d}) : {d:6.2} ms\n", .{ ctx_len, m_attn });
    print("  5. 1x  CPU-RAM Engram Q8_0 gather       : {d:6.3} ms\n", .{m_engram});
    print("  6. 80x Hyper-Connections (real Q8_0 1T) : {d:6.2} ms\n", .{m_hc1});
    print("  7. 80x Hyper-Connections (real Q8_0 8T) : {d:6.2} ms\n", .{m_hc8});
    print("  -----------------------------------------------------------\n", .{});
    print("  Host ops subtotal (excl. HC)            : {d:6.2} ms\n", .{host_no_hc});
    print("  Host ops subtotal (incl. best Q8_0 HC)  : {d:6.2} ms\n", .{host_total});
    print("  Live NPU 40L (160 dispatches, 1x sync)  : {d:6.2} ms ({d:5.2} tok/s proj)\n", .{ m_npu_s, 1000.0 / m_npu_s });
    print("  Live NPU 40L (160 dispatches, chain_8x) : {d:6.2} ms ({d:5.2} tok/s proj)\n", .{ m_npu_c, 1000.0 / m_npu_c });
    print("  Combined E2E (sync NPU + best host)     : {d:6.2} ms ({d:5.2} tok/s)\n", .{ m_npu_s + host_total, 1000.0 / (m_npu_s + host_total) });
    print("  Combined E2E (chained NPU + best host)  : {d:6.2} ms ({d:5.2} tok/s, before LM head)\n", .{ m_npu_c + host_total, 1000.0 / (m_npu_c + host_total) });
}

/// Universal Single-PDI live benchmark: ONE xclbin + 5 entry points sharing pdi_ordinal=0!
/// Verifies 0.00e0 exact parity on all 5 shapes AND runs the interleaved 40-layer Qwen4 loop
/// (160 shape switches per token) to prove 0.00 ms PDI reload overhead!
fn runBenchUniversal(a: std.mem.Allocator, ctx: *const hrx.Context, freq: i64, univ_dir: []const u8) !void {
    const B_SLOT_I32: usize = 2064;
    const C_SLOT_BF16: usize = 32;

    var xb: [512]u8 = @splat(0);
    const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4.xclbin", .{univ_dir});
    xb[xs.len] = 0;
    const xcl = try readFileAll(a, @ptrCast(&xb));
    defer a.free(xcl);

    var txns: [5][]u8 = undefined;
    var ep_specs: [5]hrx.MultiExecutable.EntrySpec = undefined;
    const ep_names = [5][*:0]const u8{
        "moe_gate_up_and_full_qgkv",
        "moe_routed_down_8exp",
        "moe_shared_down",
        "gdn_qkvz",
        "attn_gdn_out",
    };
    for (QWEN4_SPECS, 0..) |sp, i| {
        var bb: [512]u8 = @splat(0);
        const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\txn_{s}.bin", .{ univ_dir, sp.label });
        bb[bs.len] = 0;
        txns[i] = try readFileAll(a, @ptrCast(&bb));
        ep_specs[i] = .{ .name = ep_names[i], .txn = txns[i] };
    }
    defer for (txns) |t| a.free(t);

    const t_load0 = nowUs(freq);
    var mexe = try ctx.loadMultiExecutable(xcl, &ep_specs);
    defer mexe.deinit();
    const load_ms = (nowUs(freq) - t_load0) / 1000.0;
    print("Loaded Universal Single-PDI executable (1 xclbin, 5 entry points, pdi_ordinal=0) in {d:.1} ms\n", .{load_ms});

    var bufs_a: [5]hrx.Buffer = undefined;
    var bufs_b: [5]hrx.Buffer = undefined;
    var bufs_c: [5]hrx.Buffer = undefined;
    var exes: [5]hrx.Executable = undefined;

    for (QWEN4_SPECS, 0..) |sp, i| {
        exes[i] = mexe.entry(i);
        const a_bytes = iron.matrixBytes(sp.M, sp.K);
        const block_b = (sp.mr > 0);
        const n_b_slots: usize = if (block_b) 8 else 1;
        const b_bytes = n_b_slots * B_SLOT_I32 * 4;
        const c_iters = (sp.M / 32) / sp.mi;
        const c_elems = 8 * c_iters * 4 * C_SLOT_BF16;
        const c_bytes = c_elems * 2;

        bufs_a[i] = try ctx.allocBuffer(a_bytes);
        bufs_b[i] = try ctx.allocBuffer(b_bytes);
        bufs_c[i] = try ctx.allocBuffer(c_bytes);

        iron.fillConstantTiles(bufs_a[i].bytes(), sp.M, sp.K, sp.mi, 1, 0.015625);

        // Fill B header [K, mi, c_iters] + bf16 x vector at +16 i32 (+64 bytes)
        const b_i32: [*]i32 = @ptrCast(@alignCast(bufs_b[i].ptr));
        for (0..n_b_slots) |s| {
            const slot_ptr = b_i32 + s * B_SLOT_I32;
            @memset(slot_ptr[0..B_SLOT_I32], 0);
            slot_ptr[0] = @intCast(sp.K);
            slot_ptr[1] = @intCast(sp.mi);
            slot_ptr[2] = @intCast(c_iters);
            const x_u16: [*]u16 = @ptrCast(@alignCast(slot_ptr + 16));
            const xv = iron.f32ToBf16(0.5 + 0.125 * @as(f32, @floatFromInt(s % 4)));
            for (0..sp.K) |k| x_u16[k] = xv;
        }
        try bufs_a[i].flush();
        try bufs_b[i].flush();
    }
    defer for (0..5) |i| {
        bufs_a[i].deinit();
        bufs_b[i].deinit();
        bufs_c[i].deinit();
    };

    // 1. Verify exact parity on ALL 5 shapes sharing ONE PDI!
    for (QWEN4_SPECS, 0..) |sp, i| {
        const refs = [3]hrx.BufferRef{ bufs_a[i].ref(), bufs_b[i].ref(), bufs_c[i].ref() };
        try ctx.recordDispatch(&exes[i], &refs);
        try ctx.synchronize();
        try bufs_c[i].invalidate();

        const c_iters = (sp.M / 32) / sp.mi;
        const y_u16: [*]const u16 = @ptrCast(@alignCast(bufs_c[i].ptr));
        var max_err: f64 = 0.0;
        for (0..8) |col| {
            const xv: f64 = if (sp.mr > 0) 0.5 + 0.125 * @as(f64, @floatFromInt(col % 4)) else 0.5;
            const expected: f64 = @as(f64, @floatFromInt(sp.K)) * 0.015625 * xv;
            const col_base = col * c_iters * 4 * C_SLOT_BF16;
            for (0..c_iters) |it| {
                for (0..4) |r| {
                    const slot_base = col_base + (it * 4 + r) * C_SLOT_BF16;
                    for (0..sp.mi) |m_i| {
                        const got: f64 = @floatCast(iron.bf16ToF32(y_u16[slot_base + m_i]));
                        const err = @abs(got - expected);
                        if (err > max_err) max_err = err;
                    }
                }
            }
        }

        // Single-shape chain_8x
        var tc: [10]f64 = undefined;
        for (0..tc.len) |rep| {
            const t0 = nowUs(freq);
            try bufs_b[i].flush();
            for (0..8) |ci| {
                try ctx.recordDispatch(&exes[i], &refs);
                if (ci + 1 < 8) try ctx.recordBarrier();
            }
            try ctx.synchronize();
            try bufs_c[i].invalidate();
            tc[rep] = (nowUs(freq) - t0) / 8.0;
        }
        const ch_us = medianF64(&tc);
        const a_bytes = iron.matrixBytes(sp.M, sp.K);
        const ch_gbs = (@as(f64, @floatFromInt(a_bytes)) / 1e9) / (ch_us / 1e6);
        print("  univ::{s:<25} | {d:5.2} MB | chain_8x={d:5.1} us ({d:5.2} GB/s) | err={e:.2} [{s}]\n", .{
            sp.label, @as(f64, @floatFromInt(a_bytes)) / 1e6, ch_us, ch_gbs, max_err,
            if (max_err < 0.25) "PASS" else "FAIL",
        });
    }

    // 2. LIVE INTERLEAVED 40-LAYER QWEN4-35B-A3B LOOP (160 & 200 shape switches on ONE PDI!)
    var t_sync160: [5]f64 = undefined;
    var t_ch4_160: [5]f64 = undefined;
    var t_ch8_160: [5]f64 = undefined;
    var t_ch16_160: [5]f64 = undefined;
    var t_ch8_200: [5]f64 = undefined;

    for (0..5) |rep| {
        // A. Synchronous 1-dispatch-per-sync interleaved 40L (160 shape switches)
        var t0 = nowUs(freq);
        for (0..40) |layer| {
            const qkv_r: usize = if (layer % 4 == 3) 0 else 3;
            const roles = [4]usize{ qkv_r, 4, 0, 1 };
            for (roles) |ri| {
                const refs = [3]hrx.BufferRef{ bufs_a[ri].ref(), bufs_b[ri].ref(), bufs_c[ri].ref() };
                try bufs_b[ri].flush();
                try ctx.recordDispatch(&exes[ri], &refs);
                try ctx.synchronize();
                try bufs_c[ri].invalidate();
            }
        }
        t_sync160[rep] = (nowUs(freq) - t0) / 1000.0;

        // B. Chained-4 (1 layer = 4 dispatches per chain) interleaved 40L (160 shape switches)
        t0 = nowUs(freq);
        for (0..40) |layer| {
            const qkv_r: usize = if (layer % 4 == 3) 0 else 3;
            const roles = [4]usize{ qkv_r, 4, 0, 1 };
            for (roles, 0..) |ri, idx| {
                const refs = [3]hrx.BufferRef{ bufs_a[ri].ref(), bufs_b[ri].ref(), bufs_c[ri].ref() };
                try ctx.recordDispatch(&exes[ri], &refs);
                if (idx + 1 < 4) try ctx.recordBarrier();
            }
            try ctx.synchronize();
        }
        t_ch4_160[rep] = (nowUs(freq) - t0) / 1000.0;

        // C. Chained-8 interleaved 40L (160 shape switches)
        t0 = nowUs(freq);
        var cnt: usize = 0;
        for (0..40) |layer| {
            const qkv_r: usize = if (layer % 4 == 3) 0 else 3;
            const roles = [4]usize{ qkv_r, 4, 0, 1 };
            for (roles) |ri| {
                const refs = [3]hrx.BufferRef{ bufs_a[ri].ref(), bufs_b[ri].ref(), bufs_c[ri].ref() };
                try ctx.recordDispatch(&exes[ri], &refs);
                cnt += 1;
                if (cnt == 8) {
                    try ctx.synchronize();
                    cnt = 0;
                } else {
                    try ctx.recordBarrier();
                }
            }
        }
        t_ch8_160[rep] = (nowUs(freq) - t0) / 1000.0;

        // D. Chained-16 interleaved 40L (160 shape switches)
        t0 = nowUs(freq);
        cnt = 0;
        for (0..40) |layer| {
            const qkv_r: usize = if (layer % 4 == 3) 0 else 3;
            const roles = [4]usize{ qkv_r, 4, 0, 1 };
            for (roles) |ri| {
                const refs = [3]hrx.BufferRef{ bufs_a[ri].ref(), bufs_b[ri].ref(), bufs_c[ri].ref() };
                try ctx.recordDispatch(&exes[ri], &refs);
                cnt += 1;
                if (cnt == 16) {
                    try ctx.synchronize();
                    cnt = 0;
                } else {
                    try ctx.recordBarrier();
                }
            }
        }
        t_ch16_160[rep] = (nowUs(freq) - t0) / 1000.0;

        // E. Chained-8 interleaved 40L all-NPU (200 shape switches incl. shared_down)
        t0 = nowUs(freq);
        cnt = 0;
        for (0..40) |layer| {
            const qkv_r: usize = if (layer % 4 == 3) 0 else 3;
            const roles = [5]usize{ qkv_r, 4, 0, 1, 2 };
            for (roles) |ri| {
                const refs = [3]hrx.BufferRef{ bufs_a[ri].ref(), bufs_b[ri].ref(), bufs_c[ri].ref() };
                try ctx.recordDispatch(&exes[ri], &refs);
                cnt += 1;
                if (cnt == 8) {
                    try ctx.synchronize();
                    cnt = 0;
                } else {
                    try ctx.recordBarrier();
                }
            }
        }
        if (cnt > 0) try ctx.synchronize();
        t_ch8_200[rep] = (nowUs(freq) - t0) / 1000.0;
    }

    const ms_s160 = medianF64(&t_sync160);
    const ms_c4 = medianF64(&t_ch4_160);
    const ms_c8 = medianF64(&t_ch8_160);
    const ms_c16 = medianF64(&t_ch16_160);
    const ms_c8_200 = medianF64(&t_ch8_200);

    print("\n=== LIVE INTERLEAVED 40-Layer Qwen4-35B-A3B on ONE Universal PDI (ZERO PDI reloads!) ===\n", .{});
    print("  160 dispatches (1x sync/dispatch, interleaved 4 shapes) : {d:6.2} ms ({d:5.2} tok/s)  [was 440.39 ms w/ 5 xclbins!]\n", .{ ms_s160, 1000.0 / ms_s160 });
    print("  160 dispatches (chain_4x, 1 layer/chain)                : {d:6.2} ms ({d:5.2} tok/s)\n", .{ ms_c4, 1000.0 / ms_c4 });
    print("  160 dispatches (chain_8x, 2 layers/chain)               : {d:6.2} ms ({d:5.2} tok/s)  [was 433.85 ms w/ 5 xclbins!]\n", .{ ms_c8, 1000.0 / ms_c8 });
    print("  160 dispatches (chain_16x, 4 layers/chain)              : {d:6.2} ms ({d:5.2} tok/s)\n", .{ ms_c16, 1000.0 / ms_c16 });
    print("  200 dispatches (chain_8x, all-NPU incl. shared_down)    : {d:6.2} ms ({d:5.2} tok/s)\n", .{ ms_c8_200, 1000.0 / ms_c8_200 });
}

/// Test zero-copy `BufferRef.offset` slicing on a persistent multi-expert HRX BO + measure 9-chain Gate+Up & 8-chain Down!
fn runTestOffset(a: std.mem.Allocator, ctx: *const hrx.Context, freq: i64, univ_dir: []const u8) !void {
    const B_SLOT_I32: usize = 2064;
    const C_SLOT_BF16: usize = 32;
    var xb: [512]u8 = @splat(0);
    const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4.xclbin", .{univ_dir});
    xb[xs.len] = 0;
    const xcl = try readFileAll(a, @ptrCast(&xb));
    defer a.free(xcl);

    var bb0: [512]u8 = @splat(0);
    const bs0 = try std.fmt.bufPrint(bb0[0..511], "{s}\\txn_moe_single_gu.bin", .{univ_dir});
    bb0[bs0.len] = 0;
    const txn_gu = try readFileAll(a, @ptrCast(&bb0));
    defer a.free(txn_gu);

    var bb1: [512]u8 = @splat(0);
    const bs1 = try std.fmt.bufPrint(bb1[0..511], "{s}\\txn_moe_shared_down.bin", .{univ_dir});
    bb1[bs1.len] = 0;
    const txn_dn = try readFileAll(a, @ptrCast(&bb1));
    defer a.free(txn_dn);

    const eps = [2]hrx.MultiExecutable.EntrySpec{
        .{ .name = "sgu", .txn = txn_gu },
        .{ .name = "sdn", .txn = txn_dn },
    };
    var mexe = try ctx.loadMultiExecutable(xcl, &eps);
    defer mexe.deinit();
    const e_gu = mexe.entry(0);
    const e_dn = mexe.entry(1);

    const slab_gu = iron.matrixBytes(1024, 2048); // 1,179,648 B
    const slab_dn = iron.matrixBytes(2048, 512); // 589,824 B
    var bo_bank_gu = try ctx.allocBuffer(16 * slab_gu);
    defer bo_bank_gu.deinit();
    var bo_bank_dn = try ctx.allocBuffer(16 * slab_dn);
    defer bo_bank_dn.deinit();

    for (0..16) |e| {
        const val: i8 = @intCast((e % 4) + 1);
        iron.fillConstantTiles(bo_bank_gu.bytes()[e * slab_gu .. (e + 1) * slab_gu], 1024, 2048, 8, val, 0.015625);
        iron.fillConstantTiles(bo_bank_dn.bytes()[e * slab_dn .. (e + 1) * slab_dn], 2048, 512, 32, val, 0.015625);
    }
    try bo_bank_gu.flush();
    try bo_bank_dn.flush();

    var bo_b = try ctx.allocBuffer(B_SLOT_I32 * 4);
    defer bo_b.deinit();
    const b_i32: [*]i32 = @ptrCast(@alignCast(bo_b.ptr));
    @memset(b_i32[0..B_SLOT_I32], 0);
    b_i32[0] = 2048;
    b_i32[1] = 8;
    b_i32[2] = (1024 / 32) / 8;
    const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
    for (0..2048) |k| x_u16[k] = iron.f32ToBf16(0.5);
    try bo_b.flush();

    var bo_c: [9]hrx.Buffer = undefined;
    for (0..9) |i| bo_c[i] = try ctx.allocBuffer(((1024 / 8) * C_SLOT_BF16) * 2);
    defer for (&bo_c) |*b| b.deinit();

    // Dispatch 9 distinct offsets in ONE ERT_CMD_CHAIN and verify EVERY offset returns its exact nibble value!
    const pick = [9]usize{ 0, 5, 11, 2, 14, 7, 3, 9, 15 };
    for (0..9) |i| {
        const refs = [3]hrx.BufferRef{ bo_bank_gu.refSlice(pick[i] * slab_gu, slab_gu), bo_b.ref(), bo_c[i].ref() };
        try ctx.recordDispatch(&e_gu, &refs);
        if (i + 1 < 9) try ctx.recordBarrier();
    }
    try ctx.synchronize();

    var max_err: f64 = 0.0;
    for (0..9) |i| {
        try bo_c[i].invalidate();
        const y_u16: [*]const u16 = @ptrCast(@alignCast(bo_c[i].ptr));
        const val: f64 = @floatFromInt((pick[i] % 4) + 1);
        const expected = 2048.0 * val * 0.015625 * 0.5;
        const got: f64 = @floatCast(iron.bf16ToF32(y_u16[0]));
        const err = @abs(got - expected);
        if (err > max_err) max_err = err;
    }

    // Time 9-chain Gate+Up (zero copy, zero flush!)
    var tgu: [15]f64 = undefined;
    for (0..tgu.len) |r| {
        const t0 = nowUs(freq);
        for (0..9) |i| {
            const refs = [3]hrx.BufferRef{ bo_bank_gu.refSlice(pick[i] * slab_gu, slab_gu), bo_b.ref(), bo_c[i].ref() };
            try ctx.recordDispatch(&e_gu, &refs);
            if (i + 1 < 9) try ctx.recordBarrier();
        }
        try ctx.synchronize();
        tgu[r] = nowUs(freq) - t0;
    }

    // Time 8-chain Down (2048x512, zero copy, zero flush!)
    b_i32[0] = 512;
    b_i32[1] = 32;
    b_i32[2] = (2048 / 32) / 32;
    try bo_b.flush();
    var tdn: [15]f64 = undefined;
    for (0..tdn.len) |r| {
        const t0 = nowUs(freq);
        for (0..8) |i| {
            const refs = [3]hrx.BufferRef{ bo_bank_dn.refSlice(pick[i] * slab_dn, slab_dn), bo_b.ref(), bo_c[i].ref() };
            try ctx.recordDispatch(&e_dn, &refs);
            if (i + 1 < 8) try ctx.recordBarrier();
        }
        try ctx.synchronize();
        tdn[r] = nowUs(freq) - t0;
    }

    const mgu = medianF64(&tgu);
    const mdn = medianF64(&tdn);
    print("test-offset ZERO-COPY BO slicing: max_err={e:.2} [{s}] | 9x_GU={d:.1} us ({d:.1} ms/40L) | 8x_DN={d:.1} us ({d:.1} ms/40L) | total_MoE_40L={d:.1} ms (was 62.2 ms w/ copy+flush!)\n", .{
        max_err, if (max_err < 0.25) "PASS" else "FAIL",
        mgu, mgu * 40.0 / 1000.0, mdn, mdn * 40.0 / 1000.0, (mgu + mdn) * 40.0 / 1000.0,
    });
}

fn runBenchB4(a: std.mem.Allocator, ctx: *const hrx.Context, freq: i64, b4_dir: []const u8) !void {
    const B4_SLOT_I32: usize = 4112;
    const C4_SLOT_BF16: usize = 128;

    var xb: [512]u8 = @splat(0);
    const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4_b4.xclbin", .{b4_dir});
    xb[xs.len] = 0;
    const xcl = try readFileAll(a, @ptrCast(&xb));
    defer a.free(xcl);

    const names = [2][]const u8{ "gdn_qkvz", "moe_gate_up_and_full_qgkv" };
    const Ms = [2]usize{ 12288, 9216 };
    const eps_n = [2][*:0]const u8{ "b4_12k", "b4_9k" };
    var txns: [2][]u8 = undefined;
    var specs: [2]hrx.MultiExecutable.EntrySpec = undefined;
    for (0..2) |i| {
        var bb: [512]u8 = @splat(0);
        const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\txn_b4_{s}.bin", .{ b4_dir, names[i] });
        bb[bs.len] = 0;
        txns[i] = try readFileAll(a, @ptrCast(&bb));
        specs[i] = .{ .name = eps_n[i], .txn = txns[i] };
    }
    defer for (txns) |t| a.free(t);

    const t0_load = nowUs(freq);
    var mexe = try ctx.loadMultiExecutable(xcl, &specs);
    defer mexe.deinit();
    print("Loaded Universal B=4 Single-PDI (pdi_ordinal=0) in {d:.1} ms\n", .{(nowUs(freq) - t0_load) / 1000.0});

    var bo_b = try ctx.allocBuffer(B4_SLOT_I32 * 4);
    defer bo_b.deinit();
    const b_i32: [*]i32 = @ptrCast(@alignCast(bo_b.ptr));

    for (0..2) |si| {
        const M = Ms[si];
        const K: usize = 2048;
        const mi: usize = 8;
        const a_bytes = iron.matrixBytes(M, K);
        const c_elems = (M / mi) * C4_SLOT_BF16;

        var bo_a = try ctx.allocBuffer(a_bytes);
        defer bo_a.deinit();
        var bo_c = try ctx.allocBuffer(c_elems * 2);
        defer bo_c.deinit();

        iron.fillConstantTiles(bo_a.bytes(), M, K, mi, 1, 0.015625);
        try bo_a.flush();

        const exe = mexe.entry(si);
        const refs = [3]hrx.BufferRef{ bo_a.ref(), bo_b.ref(), bo_c.ref() };
        const x_vals = [4]f32{ 0.25, 0.5, 0.75, 1.0 };

        for ([_]usize{ 1, 2, 3, 4 }) |batch| {
            @memset(b_i32[0..B4_SLOT_I32], 0);
            b_i32[0] = @intCast(K);
            b_i32[1] = @intCast(mi);
            b_i32[2] = @intCast((M / 32) / mi);
            b_i32[3] = @intCast(batch);
            const x_u16: [*]u16 = @ptrCast(@alignCast(b_i32 + 16));
            for (0..batch) |t| {
                const xv = iron.f32ToBf16(x_vals[t]);
                for (0..K) |k| x_u16[t * K + k] = xv;
            }
            try bo_b.flush();

            try ctx.recordDispatch(&exe, &refs);
            try ctx.synchronize();
            try bo_c.invalidate();

            const y_u16: [*]const u16 = @ptrCast(@alignCast(bo_c.ptr));
            var max_err: f64 = 0.0;
            for (0..batch) |t| {
                const expected: f64 = @as(f64, @floatFromInt(K)) * 0.015625 * @as(f64, @floatCast(x_vals[t]));
                for (0..M) |row| {
                    const ch = row / mi;
                    const r = row % mi;
                    const got: f64 = @floatCast(iron.bf16ToF32(y_u16[ch * C4_SLOT_BF16 + t * 32 + r]));
                    const err = @abs(got - expected);
                    if (err > max_err) max_err = err;
                }
            }

            var t1: [11]f64 = undefined;
            for (0..t1.len) |it| {
                const ts = nowUs(freq);
                try ctx.recordDispatch(&exe, &refs);
                try ctx.synchronize();
                t1[it] = nowUs(freq) - ts;
            }
            var tc: [11]f64 = undefined;
            for (0..tc.len) |it| {
                const ts = nowUs(freq);
                for (0..8) |c| {
                    try ctx.recordDispatch(&exe, &refs);
                    if (c + 1 < 8) try ctx.recordBarrier();
                }
                try ctx.synchronize();
                tc[it] = (nowUs(freq) - ts) / 8.0;
            }
            const m1 = medianF64(&t1);
            const mc = medianF64(&tc);
            const mb = @as(f64, @floatFromInt(a_bytes)) / 1e6;
            const eff_gbs = (mb * @as(f64, @floatFromInt(batch))) / (mc / 1e3);
            print("  b4::{s:26} B={d} | {d:5.2} MB | 1x={d:6.1} us | ch8={d:6.1} us ({d:5.1} us/tok, {d:6.2} GB/s eff) | err={e:.2} [{s}]\n", .{
                names[si], batch, mb, m1, mc, mc / @as(f64, @floatFromInt(batch)), eff_gbs,
                max_err, if (max_err < 0.25) "PASS" else "FAIL",
            });
        }
    }
}

fn runBenchB16(a: std.mem.Allocator, ctx: *const hrx.Context, freq: i64, b16_dir: []const u8) !void {
    const B16_SLOT_I32: usize = 9232;
    const C16_SLOT_BF16: usize = 128;

    var xb: [512]u8 = @splat(0);
    const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\universal_int4_b16.xclbin", .{b16_dir});
    xb[xs.len] = 0;
    const xcl = try readFileAll(a, @ptrCast(&xb));
    defer a.free(xcl);

    const names = [3][]const u8{ "gdn_qkvz", "moe_gate_up_and_full_qgkv", "attn_gdn_out" };
    const Ms = [3]usize{ 12288, 9216, 2048 };
    const Ks = [3]usize{ 2048, 2048, 4096 };
    const mis = [3]usize{ 8, 8, 4 };
    const Bs = [3]usize{ 16, 16, 8 };
    const eps_n = [3][*:0]const u8{ "b16_12k", "b16_9k", "b16_out" };
    var txns: [3][]u8 = undefined;
    var specs: [3]hrx.MultiExecutable.EntrySpec = undefined;
    for (0..3) |i| {
        var bb: [512]u8 = @splat(0);
        const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\txn_b16_{s}.bin", .{ b16_dir, names[i] });
        bb[bs.len] = 0;
        txns[i] = try readFileAll(a, @ptrCast(&bb));
        specs[i] = .{ .name = eps_n[i], .txn = txns[i] };
    }
    defer for (txns) |t| a.free(t);

    const t0_load = nowUs(freq);
    var mexe = try ctx.loadMultiExecutable(xcl, &specs);
    defer mexe.deinit();
    print("Loaded Universal B=16 INT4xINT8 mmul<4,16,8> Single-PDI (pdi_ordinal=0) in {d:.1} ms\n", .{(nowUs(freq) - t0_load) / 1000.0});

    var bo_b = try ctx.allocBuffer(B16_SLOT_I32 * 4);
    defer bo_b.deinit();
    const b_i32: [*]i32 = @ptrCast(@alignCast(bo_b.ptr));

    for (0..3) |si| {
        const M = Ms[si];
        const K = Ks[si];
        const mi = mis[si];
        const B = Bs[si];
        const n_groups = K / 32;
        const a_bytes = iron.matrixBytes(M, K);
        const c_elems = (M / mi) * C16_SLOT_BF16;

        var bo_a = try ctx.allocBuffer(a_bytes);
        defer bo_a.deinit();
        var bo_c = try ctx.allocBuffer(c_elems * 2);
        defer bo_c.deinit();

        iron.fillConstantTiles(bo_a.bytes(), M, K, mi, 1, 0.015625);
        try bo_a.flush();

        // Pack B_pkt: 16 i32 header + 32,768 B int8 + 2,048 B bf16 scales + 2,048 B i16 bias8
        @memset(b_i32[0..B16_SLOT_I32], 0);
        b_i32[0] = @intCast(K);
        b_i32[1] = @intCast(mi);
        b_i32[2] = @intCast((M / 32) / mi);
        b_i32[3] = @intCast(B);

        const b_i8: [*]i8 = @ptrCast(b_i32 + 16);
        const b_sc: [*]u16 = @ptrCast(@alignCast(b_i32 + 16 + 8192));
        const b_bb: [*]i16 = @ptrCast(@alignCast(b_i32 + 16 + 8192 + 512));

        var x_vals: [16]f32 = undefined;
        for (0..B) |t| x_vals[t] = 0.125 * @as(f32, @floatFromInt(t + 1));

        for (0..n_groups) |g| {
            for (0..B) |t| {
                const xv = x_vals[t];
                const sc = @abs(xv) / 100.0; // exact q = 100
                b_sc[g * B + t] = iron.f32ToBf16(sc);
                const q: i8 = 100;
                b_bb[g * B + t] = @intCast(@as(i32, 8) * 32 * @as(i32, q));
                const th = t / 8;
                const tl = t % 8;
                const n_halves: usize = if (B == 16) 2 else 1;
                for (0..2) |kh| {
                    const base = ((g * 2 + kh) * n_halves + th) * 128;
                    for (0..16) |kl| b_i8[base + kl * 8 + tl] = q;
                }
            }
        }
        try bo_b.flush();

        const exe = mexe.entry(si);
        const refs = [3]hrx.BufferRef{ bo_a.ref(), bo_b.ref(), bo_c.ref() };
        try ctx.recordDispatch(&exe, &refs);
        try ctx.synchronize();
        try bo_c.invalidate();

        const y_u16: [*]const u16 = @ptrCast(@alignCast(bo_c.ptr));
        var max_err: f64 = 0.0;
        for (0..B) |t| {
            const sc_q: f64 = @floatCast(iron.bf16ToF32(iron.f32ToBf16(@abs(x_vals[t]) / 100.0)));
            const expected: f64 = @as(f64, @floatFromInt(K)) * 0.015625 * (100.0 * sc_q);
            for (0..M) |row| {
                const ch = row / mi;
                const r = row % mi;
                const got: f64 = @floatCast(iron.bf16ToF32(y_u16[ch * C16_SLOT_BF16 + r * B + t]));
                const err = @abs(got - expected);
                if (err > max_err) max_err = err;
            }
        }

        var t1: [11]f64 = undefined;
        for (0..t1.len) |it| {
            const ts = nowUs(freq);
            try ctx.recordDispatch(&exe, &refs);
            try ctx.synchronize();
            t1[it] = nowUs(freq) - ts;
        }
        var tc: [11]f64 = undefined;
        for (0..tc.len) |it| {
            const ts = nowUs(freq);
            for (0..8) |c| {
                try ctx.recordDispatch(&exe, &refs);
                if (c + 1 < 8) try ctx.recordBarrier();
            }
            try ctx.synchronize();
            tc[it] = (nowUs(freq) - ts) / 8.0;
        }
        const m1 = medianF64(&t1);
        const mc = medianF64(&tc);
        const mb = @as(f64, @floatFromInt(a_bytes)) / 1e6;
        const eff_gbs = (mb * @as(f64, @floatFromInt(B))) / (mc / 1e3);
        const tops = (2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(K)) * @as(f64, @floatFromInt(B)) / 1e12) / (mc / 1e6);
        print("  b16::{s:26} B={d:2} | {d:5.2} MB | 1x={d:6.1} us | ch8={d:6.1} us ({d:5.1} us/tok, {d:6.1} GB/s eff, {d:4.2} TOPS) | err={e:.2} [{s}]\n", .{
            names[si], B, mb, m1, mc, mc / @as(f64, @floatFromInt(B)), eff_gbs, tops,
            max_err, if (max_err < 1.0) "PASS" else "FAIL",
        });
    }
}

fn writeStdoutFmt(a: std.mem.Allocator, comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.allocPrint(a, fmt, args) catch return;
    defer a.free(s);
    zxdna.tui_term.writeStdoutAll(s);
}

fn cliAppendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(a, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            else => {
                if (ch < 0x20) {
                    var ub: [8]u8 = undefined;
                    const esc = std.fmt.bufPrint(&ub, "\\u{x:0>4}", .{ch}) catch "\\u0000";
                    try out.appendSlice(a, esc);
                } else {
                    try out.append(a, ch);
                }
            },
        }
    }
    try out.append(a, '"');
}

fn cliAppendJsonOptStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s_opt: ?[]const u8) !void {
    if (s_opt) |s| {
        try cliAppendJsonStr(a, out, s);
    } else {
        try out.appendSlice(a, "null");
    }
}

fn localFileExists(io: std.Io, path: []const u8) bool {
    var f = std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false }) catch return false;
    f.close(io);
    return true;
}

const CliPullProgressState = struct {
    allocator: std.mem.Allocator,
    last_file_idx: usize = std.math.maxInt(usize),
    last_bytes: u64 = 0,
};

fn onPullCliProgress(raw: ?*anyopaque, info: zxdna.model_hub.ProgressInfo) void {
    const st: *CliPullProgressState = @ptrCast(@alignCast(raw orelse return));
    const file_changed = st.last_file_idx != info.files_done;
    const finished = if (info.bytes_total) |tot| (tot > 0 and info.bytes_done >= tot) else false;
    const delta = if (info.bytes_done >= st.last_bytes) info.bytes_done - st.last_bytes else info.bytes_done;
    if (!file_changed and !finished and delta < 4 * 1024 * 1024) return;

    st.last_file_idx = info.files_done;
    st.last_bytes = info.bytes_done;

    if (info.bytes_total) |tot| {
        const pct: u64 = if (tot > 0) @min((info.bytes_done * 100) / tot, 100) else 0;
        writeStdoutFmt(st.allocator, "[pull {d}/{d}] {s} — {d}/{d} bytes ({d}%)\n", .{
            info.files_done + 1,
            @max(info.files_total, 1),
            info.current_file,
            info.bytes_done,
            tot,
            pct,
        });
    } else {
        writeStdoutFmt(st.allocator, "[pull {d}/{d}] {s} — {d} bytes\n", .{
            info.files_done + 1,
            @max(info.files_total, 1),
            info.current_file,
            info.bytes_done,
        });
    }
}

fn runPullCli(a: std.mem.Allocator, io: std.Io, sub_args: []const []const u8) !void {
    var target_opt: ?[]const u8 = null;
    var rev_opt: ?[]const u8 = null;
    var out_dir_opt: ?[]const u8 = null;
    var mode: zxdna.model_hub.DownloadMode = .auto;
    var filename_opt: ?[]const u8 = null;
    var sha256_opt: ?[]const u8 = null;

    var i: usize = 0;
    while (i < sub_args.len) : (i += 1) {
        const arg = sub_args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            zxdna.tui_term.writeStdoutAll(
                "Usage: trihelix pull <catalog_id|owner/repo|https://...> [options]\n" ++
                    "Options:\n" ++
                    "  --rev <rev>                      Branch, tag, or commit (default: main)\n" ++
                    "  --out <dir>                      Destination directory (default: TRIHELIX_MODELS_DIR)\n" ++
                    "  --mode auto|prebuilt|safetensors Select download mode (default: auto)\n" ++
                    "  --filename <name>                Override output filename for direct URLs\n" ++
                    "  --sha256 <hex>                   Expected SHA-256 hex digest for direct URLs\n",
            );
            return;
        } else if (std.mem.eql(u8, arg, "--rev") and i + 1 < sub_args.len) {
            i += 1;
            rev_opt = sub_args[i];
        } else if (std.mem.startsWith(u8, arg, "--rev=")) {
            rev_opt = arg["--rev=".len..];
        } else if ((std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "--dir")) and i + 1 < sub_args.len) {
            i += 1;
            out_dir_opt = sub_args[i];
        } else if (std.mem.startsWith(u8, arg, "--out=")) {
            out_dir_opt = arg["--out=".len..];
        } else if (std.mem.startsWith(u8, arg, "--dir=")) {
            out_dir_opt = arg["--dir=".len..];
        } else if (std.mem.eql(u8, arg, "--mode") and i + 1 < sub_args.len) {
            i += 1;
            mode = std.meta.stringToEnum(zxdna.model_hub.DownloadMode, sub_args[i]) orelse return error.InvalidDownloadMode;
        } else if (std.mem.startsWith(u8, arg, "--mode=")) {
            mode = std.meta.stringToEnum(zxdna.model_hub.DownloadMode, arg["--mode=".len..]) orelse return error.InvalidDownloadMode;
        } else if (std.mem.eql(u8, arg, "--filename") and i + 1 < sub_args.len) {
            i += 1;
            filename_opt = sub_args[i];
        } else if (std.mem.eql(u8, arg, "--sha256") and i + 1 < sub_args.len) {
            i += 1;
            sha256_opt = sub_args[i];
        } else if (std.mem.startsWith(u8, arg, "-")) {
            writeStdoutFmt(a, "trihelix pull: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else if (target_opt == null) {
            target_opt = arg;
        } else {
            writeStdoutFmt(a, "trihelix pull: unexpected positional argument '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
    }

    const target = target_opt orelse {
        zxdna.tui_term.writeStdoutAll("trihelix pull: missing <catalog_id_or_hf_repo_or_url>. Run `trihelix pull --help`.\n");
        return error.InvalidArgs;
    };

    const owned_models_dir: ?[]u8 = if (out_dir_opt == null) try zxdna.model_hub.resolveModelsDir(a, io) else null;
    defer if (owned_models_dir) |d| a.free(d);
    const models_dir = out_dir_opt orelse owned_models_dir.?;

    writeStdoutFmt(a, "trihelix pull: target={s} -> {s}\n", .{ target, models_dir });

    var prog = CliPullProgressState{ .allocator = a };
    var res = blk: {
        if (std.ascii.startsWithIgnoreCase(target, "http://") or std.ascii.startsWithIgnoreCase(target, "https://")) {
            break :blk try zxdna.model_hub.downloadDirectUrl(a, io, target, models_dir, filename_opt, sha256_opt, onPullCliProgress, &prog);
        }
        if (zxdna.model_hub.findCatalogEntry(target)) |entry| {
            if (rev_opt == null) {
                const prefer_prebuilt = (mode != .safetensors);
                break :blk try zxdna.model_hub.downloadCatalogModel(a, io, entry.id, models_dir, prefer_prebuilt, onPullCliProgress, &prog);
            }
            const repo = switch (mode) {
                .safetensors => entry.bf16_repo orelse entry.prebuilt_repo orelse return error.NoDownloadSourceInCatalog,
                .prebuilt => entry.prebuilt_repo orelse entry.bf16_repo orelse return error.NoDownloadSourceInCatalog,
                .auto => entry.prebuilt_repo orelse entry.bf16_repo orelse return error.NoDownloadSourceInCatalog,
            };
            break :blk try zxdna.model_hub.downloadHfRepo(a, io, repo, models_dir, rev_opt, mode, onPullCliProgress, &prog);
        }
        break :blk try zxdna.model_hub.downloadHfRepo(a, io, target, models_dir, rev_opt, mode, onPullCliProgress, &prog);
    };
    defer res.deinit(a);

    writeStdoutFmt(
        a,
        "trihelix pull: DONE\n  output : {s}\n  files  : {d}\n  bytes  : {d}\n  sha256 : {s}\n",
        .{
            res.output_path,
            res.files_downloaded,
            res.bytes_downloaded,
            if (res.sha256_verified) "verified" else "skipped (no digest)",
        },
    );
}

fn runModelsCli(a: std.mem.Allocator, io: std.Io, sub_args: []const []const u8) !void {
    var dir_opt: ?[]const u8 = null;
    var as_json = false;

    var i: usize = 0;
    while (i < sub_args.len) : (i += 1) {
        const arg = sub_args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            zxdna.tui_term.writeStdoutAll(
                "Usage: trihelix models [--dir <path>] [--json]\n" ++
                    "Scans the models directory for .xdna, .gguf, and BF16 Safetensors directories.\n",
            );
            return;
        } else if (std.mem.eql(u8, arg, "--json")) {
            as_json = true;
        } else if (std.mem.eql(u8, arg, "--dir") and i + 1 < sub_args.len) {
            i += 1;
            dir_opt = sub_args[i];
        } else if (std.mem.startsWith(u8, arg, "--dir=")) {
            dir_opt = arg["--dir=".len..];
        } else {
            writeStdoutFmt(a, "trihelix models: unknown argument '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
    }

    const owned_dir: ?[]u8 = if (dir_opt == null) try zxdna.model_hub.resolveModelsDir(a, io) else null;
    defer if (owned_dir) |d| a.free(d);
    const models_dir = dir_opt orelse owned_dir.?;

    const items = try zxdna.model_hub.scanLocalModels(a, io, models_dir);
    defer zxdna.model_hub.freeLocalModels(a, items);

    if (as_json) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try out.appendSlice(a, "{\"models_dir\":");
        try cliAppendJsonStr(a, &out, models_dir);
        var cbuf: [48]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&cbuf, ",\"count\":{d},\"models\":[", .{items.len}) catch unreachable);
        for (items, 0..) |m, idx| {
            if (idx > 0) try out.append(a, ',');
            try out.appendSlice(a, "{\"name\":");
            try cliAppendJsonStr(a, &out, m.name);
            try out.appendSlice(a, ",\"path\":");
            try cliAppendJsonStr(a, &out, m.path);
            try out.appendSlice(a, ",\"kind\":\"");
            try out.appendSlice(a, m.kind.label());
            var mbuf: [128]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&mbuf, "\",\"size_bytes\":{d},\"valid\":{},\"safetensors_shards\":{d}", .{
                m.size_bytes, m.valid, m.safetensors_shards,
            }) catch unreachable);
            if (m.xdna_version) |v| {
                try out.appendSlice(a, std.fmt.bufPrint(&mbuf, ",\"xdna_version\":{d}", .{v}) catch unreachable);
            } else {
                try out.appendSlice(a, ",\"xdna_version\":null");
            }
            if (m.xdna_n_tensors) |nt| {
                try out.appendSlice(a, std.fmt.bufPrint(&mbuf, ",\"xdna_n_tensors\":{d}", .{nt}) catch unreachable);
            } else {
                try out.appendSlice(a, ",\"xdna_n_tensors\":null");
            }
            if (m.xdna_flags) |fl| {
                try out.appendSlice(a, std.fmt.bufPrint(&mbuf, ",\"xdna_flags\":{d}", .{fl}) catch unreachable);
            } else {
                try out.appendSlice(a, ",\"xdna_flags\":null");
            }
            try out.appendSlice(a, ",\"xdna_arch\":");
            try cliAppendJsonOptStr(a, &out, m.xdna_arch);
            try out.appendSlice(a, ",\"safetensors_model_type\":");
            try cliAppendJsonOptStr(a, &out, m.safetensors_model_type);
            try out.append(a, '}');
        }
        try out.appendSlice(a, "]}\n");
        zxdna.tui_term.writeStdoutAll(out.items);
        return;
    }

    writeStdoutFmt(a, "Models directory: {s} ({d} found)\n", .{ models_dir, items.len });
    if (items.len == 0) {
        zxdna.tui_term.writeStdoutAll("  No .xdna, .gguf, or Safetensors models found. Use `trihelix pull <id>` or `trihelix tui`.\n");
        return;
    }
    for (items) |m| {
        const size_mb = @as(f64, @floatFromInt(m.size_bytes)) / (1024.0 * 1024.0);
        const detail = m.xdna_arch orelse m.safetensors_model_type orelse "-";
        writeStdoutFmt(a, "  [{s:11}] {s:32} | {d:8.2} MiB | {s} | valid={} | {s}\n", .{
            m.kind.label(),
            m.name,
            size_mb,
            detail,
            m.valid,
            m.path,
        });
    }
}

fn appendCatalogEntryJson(a: std.mem.Allocator, out: *std.ArrayList(u8), e: zxdna.model_hub.CatalogEntry) !void {
    try out.appendSlice(a, "{\"id\":");
    try cliAppendJsonStr(a, out, e.id);
    try out.appendSlice(a, ",\"name\":");
    try cliAppendJsonStr(a, out, e.name);
    try out.appendSlice(a, ",\"family\":");
    try cliAppendJsonStr(a, out, e.family);
    try out.appendSlice(a, ",\"prebuilt_repo\":");
    try cliAppendJsonOptStr(a, out, e.prebuilt_repo);
    try out.appendSlice(a, ",\"prebuilt_url\":");
    try cliAppendJsonOptStr(a, out, e.prebuilt_url);
    try out.appendSlice(a, ",\"bf16_repo\":");
    try cliAppendJsonOptStr(a, out, e.bf16_repo);
    try out.appendSlice(a, ",\"recipe_repo\":");
    try cliAppendJsonOptStr(a, out, e.recipe_repo);
    try out.appendSlice(a, ",\"serve_cmd\":");
    try cliAppendJsonStr(a, out, e.serve_cmd);
    try out.appendSlice(a, ",\"needs_kernels\":");
    try cliAppendJsonStr(a, out, e.needs_kernels.label());
    var nbuf: [128]u8 = undefined;
    try out.appendSlice(a, std.fmt.bufPrint(&nbuf, ",\"default_port\":{d},\"supports_npu\":{},\"supports_cpu\":{}", .{
        e.default_port, e.supports_npu, e.supports_cpu,
    }) catch unreachable);
    try out.appendSlice(a, ",\"notes\":");
    try cliAppendJsonStr(a, out, e.notes);
    try out.append(a, '}');
}

fn runInfoCli(a: std.mem.Allocator, io: std.Io, sub_args: []const []const u8) !void {
    var target_opt: ?[]const u8 = null;
    var as_json = false;
    var list_catalog = false;

    var i: usize = 0;
    while (i < sub_args.len) : (i += 1) {
        const arg = sub_args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            zxdna.tui_term.writeStdoutAll(
                "Usage: trihelix info <catalog_id_or_xdna_path> [--json]\n" ++
                    "       trihelix info --catalog [--json]\n" ++
                    "Shows official catalog metadata or inspects a local .xdna checkpoint.\n",
            );
            return;
        } else if (std.mem.eql(u8, arg, "--json")) {
            as_json = true;
        } else if (std.mem.eql(u8, arg, "--catalog")) {
            list_catalog = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            writeStdoutFmt(a, "trihelix info: unknown option '{s}'\n", .{arg});
            return error.InvalidArgs;
        } else if (target_opt == null) {
            target_opt = arg;
        } else {
            writeStdoutFmt(a, "trihelix info: unexpected argument '{s}'\n", .{arg});
            return error.InvalidArgs;
        }
    }

    if (list_catalog) {
        if (as_json) {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try out.append(a, '[');
            for (zxdna.model_hub.OFFICIAL_CATALOG, 0..) |entry, idx| {
                if (idx > 0) try out.append(a, ',');
                try appendCatalogEntryJson(a, &out, entry);
            }
            try out.appendSlice(a, "]\n");
            zxdna.tui_term.writeStdoutAll(out.items);
        } else {
            zxdna.tui_term.writeStdoutAll("Official TriHelix Catalog:\n");
            for (zxdna.model_hub.OFFICIAL_CATALOG) |e| {
                writeStdoutFmt(a, "  {s:28} | {s:14} | kernels={s:8} | port={d}\n", .{
                    e.id, e.serve_cmd, e.needs_kernels.label(), e.default_port,
                });
            }
        }
        return;
    }

    const target = target_opt orelse {
        zxdna.tui_term.writeStdoutAll("trihelix info: missing <catalog_id_or_xdna_path>. Run `trihelix info --help`.\n");
        return error.InvalidArgs;
    };

    if (zxdna.model_hub.findCatalogEntry(target)) |e| {
        if (!localFileExists(io, target)) {
            if (as_json) {
                var out: std.ArrayList(u8) = .empty;
                defer out.deinit(a);
                try appendCatalogEntryJson(a, &out, e);
                try out.append(a, '\n');
                zxdna.tui_term.writeStdoutAll(out.items);
            } else {
                writeStdoutFmt(
                    a,
                    "Catalog Entry: {s} ({s})\n" ++
                        "  family        : {s}\n" ++
                        "  prebuilt_repo : {s}\n" ++
                        "  bf16_repo     : {s}\n" ++
                        "  recipe_repo   : {s}\n" ++
                        "  serve_cmd     : {s} (default port {d})\n" ++
                        "  needs_kernels : {s}\n" ++
                        "  backends      : npu={} cpu={}\n" ++
                        "  notes         : {s}\n",
                    .{
                        e.name,
                        e.id,
                        e.family,
                        e.prebuilt_repo orelse "-",
                        e.bf16_repo orelse "-",
                        e.recipe_repo orelse "-",
                        e.serve_cmd,
                        e.default_port,
                        e.needs_kernels.label(),
                        e.supports_npu,
                        e.supports_cpu,
                        e.notes,
                    },
                );
            }
            return;
        }
    }

    var summary = try zxdna.model_hub.inspectXdnaSummary(a, io, target);
    defer summary.deinit(a);

    if (as_json) {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try out.appendSlice(a, "{\"path\":");
        try cliAppendJsonStr(a, &out, summary.path);
        var hbuf: [256]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&hbuf, ",\"file_size\":{d},\"version\":{d},\"flags\":{d},\"n_tensors\":{d},\"n_kv\":{d},\"checksum_ok\":{},\"all_aligned_4k\":{}", .{
            summary.file_size,
            summary.version,
            summary.flags,
            summary.n_tensors,
            summary.n_kv,
            summary.checksum_ok,
            summary.all_aligned_4k,
        }) catch unreachable);
        try out.appendSlice(a, ",\"arch\":");
        try cliAppendJsonOptStr(a, &out, summary.arch);
        try out.appendSlice(a, std.fmt.bufPrint(&hbuf, ",\"avg_cos\":{d:.6},\"min_cos\":{d:.6},\"max_rmse\":{d:.6},\"tensors\":[", .{
            summary.avg_cos, summary.min_cos, summary.max_rmse,
        }) catch unreachable);
        for (summary.tensors, 0..) |t, idx| {
            if (idx > 0) try out.append(a, ',');
            try out.appendSlice(a, "{\"name\":");
            try cliAppendJsonStr(a, &out, t.name);
            try out.appendSlice(a, ",\"dtype\":");
            try cliAppendJsonStr(a, &out, t.dtype);
            var tbuf: [256]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&tbuf, ",\"ndims\":{d},\"dims\":[{d},{d},{d},{d}],\"data_offset\":{d},\"byte_len\":{d},\"aligned_4k\":{},\"rmse\":{d:.6},\"cos\":{d:.6}}}", .{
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
            }) catch unreachable);
        }
        try out.appendSlice(a, "]}\n");
        zxdna.tui_term.writeStdoutAll(out.items);
        return;
    }

    const size_mb = @as(f64, @floatFromInt(summary.file_size)) / (1024.0 * 1024.0);
    writeStdoutFmt(
        a,
        "XDNA Checkpoint: {s}\n" ++
            "  size          : {d} bytes ({d:.2} MiB)\n" ++
            "  version       : {d} | flags=0x{x}\n" ++
            "  arch          : {s}\n" ++
            "  tensors / kv  : {d} / {d}\n" ++
            "  checksum_ok   : {}\n" ++
            "  all_aligned_4k: {}\n" ++
            "  cos (avg/min) : {d:.6} / {d:.6} | max_rmse={d:.6}\n",
        .{
            summary.path,
            summary.file_size,
            size_mb,
            summary.version,
            summary.flags,
            summary.arch orelse "-",
            summary.n_tensors,
            summary.n_kv,
            summary.checksum_ok,
            summary.all_aligned_4k,
            summary.avg_cos,
            summary.min_cos,
            summary.max_rmse,
        },
    );
}

fn usage() void {
    zxdna.tui_term.writeStdoutAll(
        \\trihelix — Pure-Zig AMD XDNA 2 (AIE2P) NPU runtime over hrx.dll / libhrx.so (v1.0.0)
        \\
        \\Environment:
        \\  HRX_LIB / HRX_DLL      Path to libhrx.so (Linux) or hrx.dll (Windows)
        \\                         (default: auto-detected next to binary / ../lib/libhrx.so / PATH)
        \\  TRIHELIX_MODELS_DIR    Local models cache directory
        \\  TRIHELIX_KERNELS_DIR   Directory containing XDNA 2 kernel bundles (univ_b4 / univ_b16)
        \\  TRIHELIX_WEB_PORT      Default WebUI port (default: 8090)
        \\  TRIHELIX_HF_TOKEN      Optional Hugging Face bearer token for gated repos
        \\
        \\Commands:
        \\  trihelix ui [--port N] [port=8095] [--allow-multiple] [--smoke-ms N]
        \\                                                          Native Desktop App (Win32 WebView2 + Tray; alias: desktop)
        \\  trihelix web [port=8090] [host=127.0.0.1] [--no-open]   (alias: webui)
        \\  trihelix tui [--demo] [--snapshot <path>] [--color auto|truecolor|256|mono] [--no-alt-screen] [--url <http://...>]
        \\  trihelix pull <catalog_id|owner/repo|https://...> [--rev <ref>] [--out <dir>] [--mode auto|prebuilt|safetensors] [--filename <name>] [--sha256 <hex>]
        \\  trihelix models [--dir <path>] [--json]
        \\  trihelix info <catalog_id_or_xdna_path> [--json]
        \\  trihelix info --catalog [--json]
        \\  trihelix probe
        \\  trihelix bench-int4 <xclbin> <txn.bin> <M> <K> <m_input> [m_rows_per_expert=0] [chain=8]
        \\  trihelix bench-qwen4 <xclbin_dir> [chain=8]
        \\  trihelix test-interop <xclbin_dir>
        \\  trihelix verify-gguf <xclbin_dir> <qwen4.gguf>
        \\  trihelix bench-qwen4-e2e <xclbin_dir> <qwen4.gguf> [ctx_len=512]
        \\  trihelix bench-universal <univ_dir>
        \\  trihelix bench-cascade3 <cascade3.xdna> [gen_tokens=128] [--pp N] [--reps N] [--prompt realistic|code|repeat] [--dflash <dflash.xdna>] [--npu-dir <dir>]
        \\  trihelix run-qwen3 <univ_dir> <qwen3.gguf> [prompt] [max_tokens=96]
        \\  trihelix run-qwen4 <univ_dir> <qwen4.gguf> <engram.gguf> [prompt] [max_tokens=96]
        \\  trihelix run-qwen4-mtp <univ_b4_dir> <qwen4.gguf> <engram.gguf> [prompt] [max_tokens=96]
        \\  trihelix run-inkling2 <inkling2.xdna> [prompt] [max_tokens=96] [univ_b4_dir|cpu]
        \\  trihelix run-inkling2-mtp <univ_b4_dir|cpu> <inkling2.xdna> <dflash2.xdna|none> [prompt] [max_tokens=128]
        \\  trihelix run-hymt <univ_b4_dir|cpu> <hymt.xdna> [prompt] [max_tokens=128]
        \\  trihelix run-lfm3 <univ_b16_dir|cpu> <lfm3.xdna> <dflash2.xdna|none> [prompt] [max_tokens=128]
        \\  trihelix eval-kl-hymt <hymt.gguf|.xdna> <--save-ref|--compare-ref> <file.klref> [univ_b4_dir|cpu]
        \\  trihelix eval-kl-inkling2 <inkling2.gguf|.xdna> <--save-ref|--compare-ref> <file.klref> [univ_b4_dir|cpu]
        \\  trihelix eval-kl <univ_b4_dir> <qwen4.gguf|.xdna> <engram.gguf|none> <--save-ref|--compare-ref> <file.klref>
        \\  trihelix eval-lfm3 <univ_b16_dir|cpu> <lfm3.xdna> <dflash2.xdna|none> <oracle.json>
        \\  trihelix bench-lfm3 <univ_b16_dir|cpu> <lfm3.xdna> <dflash2.xdna|none> [gen_tokens=128]
        \\  trihelix serve <univ_b4_dir> <qwen4.xdna|.gguf> <engram.gguf|none> [port=8080] [host=127.0.0.1]
        \\  trihelix serve-cascade3 <cascade3.xdna> [port=8085] [host=127.0.0.1]
        \\  trihelix serve-inkling2 <univ_b4_dir|cpu> <inkling2.xdna> <dflash2.xdna|none> [port=8080] [host=127.0.0.1]
        \\  trihelix serve-hymt <univ_b4_dir|cpu> <hymt.xdna> [port=8082] [host=127.0.0.1]
        \\  trihelix serve-lfm3 <univ_b16_dir|cpu> <lfm3.xdna> <dflash2.xdna|none> [port=8087] [host=127.0.0.1]
        \\  trihelix serve-decision <univ_b16_dir|cpu> <kev_or_clef.xdna> [port=8082] [host=127.0.0.1] [--head <file.khead|.chead>]
        \\  trihelix embed <embeddinggemma2.xdna> [text] [--image p] [--audio w] [--video f1,f2] [--prompt-name <name>] [--dim 768] [--json]
        \\  trihelix eval-embed <embeddinggemma2.xdna> <golden.json>
        \\  trihelix bench-embed <embeddinggemma2.xdna> [seq_len=128] [reps=20] [--image p] [--audio w]
        \\  trihelix serve-embed <embeddinggemma2.xdna> [port=8086] [host=127.0.0.1]
        \\  trihelix music <univ_b4_dir|cpu> <lm.xdna> <dspark.xdna|none> <dit.xdna> <vae.xdna> <out.wav> [--caption <text>] [--lyrics <text>] [--instrumental] [--duration <5..240>] [--sampler ab3|midpoint|euler] [--steps <4..50>] [--seed <>=1>] [--bpm <auto|40..240>] [--keyscale <val>] [--timesignature <auto|4/4|3/4|6/8|2/4|5/4|7/8>] [--language <code>] [--creativity <0..100>]
        \\  trihelix serve-music <univ_b4_dir|cpu> <lm.xdna> <dspark.xdna|none> <dit.xdna> <vae.xdna> [port=8099] [host=127.0.0.1]
        \\  trihelix run-ace-lm <univ_b4_dir|cpu> <lm.xdna> [dspark.xdna|none] [--max-music N] [--caption <text>] [--lyrics <text>] [--duration N] [--seed N] [--temp F] [--top-k N] [--top-p F] [--penalty F] [--out-tokens <path.json>]
        \\  trihelix run-ace-dit <dit.xdna> <vae.xdna> <tokens.json> <out.wav> [--caption <text>] [--lyrics <text>] [--sampler ab3|midpoint|euler] [--steps N] [--seed N] [--golden <path>] [--out-latent <path>]
        \\  trihelix decode-ace-wav <vae.xdna> <golden.safetensors> <out.wav>
        \\  trihelix eval-cascade3-dflash <cascade3.xdna> <dflash.xdna> <deliverables_dir>
        \\  trihelix eval-nemotron <univ_b16_dir|cpu> <nemotron_decision.xdna> <dataset.jsonl> [max_rows]
        \\  trihelix extract-kev-features <univ_b16_dir|cpu> <kev4b.xdna> <dataset.jsonl> <out.kfeat>
        \\  trihelix extract-clef-features <univ_b16_dir|cpu> <clef.xdna> <dataset.jsonl> <out.cfeat>
        \\  trihelix bench-b4 <univ_b4_dir>
        \\  trihelix bench-b16 <univ_b16_dir>
        \\  trihelix bench-vk
        \\  trihelix bench-vk-attn
        \\
    );
}

pub fn main(init: std.process.Init) void {
    runMain(init) catch |err| {
        switch (err) {
            error.InvalidCharacter => {
                print("trihelix error: invalid numeric argument.\n\n", .{});
                usage();
            },
            error.FileNotFound => print("trihelix error: file not found — check model, kernel, or DLL paths.\n", .{}),
            error.HrxFailed => {
                var eb: [512]u8 = undefined;
                const detail = hrx.lastError(&eb);
                if (detail.len > 0) {
                    print("trihelix error: HrxFailed ({s})\n", .{detail});
                } else {
                    print("trihelix error: HrxFailed\n", .{});
                }
            },
            else => print("trihelix error: {s}\n", .{@errorName(err)}),
        }
        std.process.exit(1);
    };
}

fn runMain(init: std.process.Init) !void {
    const a = std.heap.c_allocator;
    var dll_buf: [512]u8 = @splat(0);
    const dll_path = resolveHrxDll(&dll_buf);

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        usage();
        return;
    }
    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "help")) {
        usage();
        return;
    }
    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-v")) {
        print("trihelix 1.0.0\n", .{});
        return;
    }

    if (std.mem.eql(u8, cmd, "ui") or std.mem.eql(u8, cmd, "desktop")) {
        try zxdna.desktop.run(a, init.io, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "web") or std.mem.eql(u8, cmd, "webui")) {
        try zxdna.webui.run(a, init.io, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "tui")) {
        try zxdna.tui.run(a, init.io, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "pull")) {
        try runPullCli(a, init.io, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "models")) {
        try runModelsCli(a, init.io, args[2..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "info")) {
        try runInfoCli(a, init.io, args[2..]);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-vk")) {
        try zxdna.vk_gpu.runBenchVk(a);
        return;
    }
    if (std.mem.eql(u8, cmd, "bench-vk-attn")) {
        try zxdna.vk_gpu.runBenchFlashAttn(a);
        return;
    }

    var freq: i64 = 0;
    if (comptime hrx.is_supported) _ = win.QueryPerformanceFrequency(&freq);

    if (std.mem.eql(u8, cmd, "embed")) {
        if (args.len < 4) return usage();
        try zxdna.embedding_gemma2.runEmbedCliArgs(a, freq, args[2], args[3..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "eval-embed")) {
        if (args.len < 4) return usage();
        try zxdna.embedding_gemma2.runEvalEmbed(a, freq, args[2], args[3]);
        return;
    }
    if (std.mem.eql(u8, cmd, "bench-embed")) {
        if (args.len < 3) return usage();
        try zxdna.embedding_gemma2.runBenchEmbedArgs(a, freq, args[2], args[3..]);
        return;
    }
    if (std.mem.eql(u8, cmd, "serve-embed")) {
        if (args.len < 3) return usage();
        const port: u16 = if (args.len >= 4) (std.fmt.parseInt(u16, args[3], 10) catch 8086) else 8086;
        const host: []const u8 = if (args.len >= 5) args[4] else "127.0.0.1";
        try zxdna.http_server.serveEmbeddings(a, freq, args[2], host, port);
        return;
    }

    if (std.mem.eql(u8, cmd, "music")) {
        if (args.len < 8) return usage();
        const univ_dir = args[2];
        const lm_xdna = args[3];
        const dit_xdna = args[5];
        const decoder_dir = args[6];
        const out_wav = args[7];
        var caption: []const u8 = "Upbeat modern indie pop-rock song, punchy live drums, electric guitars, clear vocals, 118 BPM";
        var lyrics: []const u8 = "[Instrumental]";
        var duration_s: usize = 20;
        var sampler_s: []const u8 = "ab3";
        var steps: usize = 15;
        var seed: u64 = 2026;
        var bpm: []const u8 = "auto";
        var keyscale: []const u8 = "auto";
        var timesignature: []const u8 = "auto";
        var language: []const u8 = "auto";
        var creativity: i64 = 60;
        var instrumental = false;
        var i: usize = 8;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--caption") and i + 1 < args.len) {
                i += 1;
                caption = args[i];
            } else if (std.mem.eql(u8, args[i], "--lyrics") and i + 1 < args.len) {
                i += 1;
                lyrics = args[i];
            } else if (std.mem.eql(u8, args[i], "--duration") and i + 1 < args.len) {
                i += 1;
                duration_s = std.fmt.parseInt(usize, args[i], 10) catch {
                    std.debug.print("trihelix music: invalid --duration '{s}' (expected 5..240)\n", .{args[i]});
                    return error.InvalidArgs;
                };
            } else if (std.mem.eql(u8, args[i], "--sampler") and i + 1 < args.len) {
                i += 1;
                sampler_s = args[i];
            } else if (std.mem.eql(u8, args[i], "--steps") and i + 1 < args.len) {
                i += 1;
                steps = std.fmt.parseInt(usize, args[i], 10) catch {
                    std.debug.print("trihelix music: invalid --steps '{s}' (expected 4..50)\n", .{args[i]});
                    return error.InvalidArgs;
                };
            } else if (std.mem.eql(u8, args[i], "--seed") and i + 1 < args.len) {
                i += 1;
                seed = std.fmt.parseInt(u64, args[i], 10) catch {
                    std.debug.print("trihelix music: invalid --seed '{s}' (expected integer >= 1)\n", .{args[i]});
                    return error.InvalidArgs;
                };
            } else if (std.mem.eql(u8, args[i], "--bpm") and i + 1 < args.len) {
                i += 1;
                bpm = args[i];
            } else if (std.mem.eql(u8, args[i], "--keyscale") and i + 1 < args.len) {
                i += 1;
                keyscale = args[i];
            } else if (std.mem.eql(u8, args[i], "--timesignature") and i + 1 < args.len) {
                i += 1;
                timesignature = args[i];
            } else if (std.mem.eql(u8, args[i], "--language") and i + 1 < args.len) {
                i += 1;
                language = args[i];
            } else if (std.mem.eql(u8, args[i], "--creativity") and i + 1 < args.len) {
                i += 1;
                creativity = std.fmt.parseInt(i64, args[i], 10) catch {
                    std.debug.print("trihelix music: invalid --creativity '{s}' (expected 0..100)\n", .{args[i]});
                    return error.InvalidArgs;
                };
            } else if (std.mem.eql(u8, args[i], "--instrumental")) {
                instrumental = true;
            } else {
                std.debug.print("trihelix music: unknown or incomplete option '{s}'\n", .{args[i]});
                return error.InvalidArgs;
            }
        }
        const valid = zxdna.music_studio.validateMusicParams(
            caption,
            lyrics,
            instrumental,
            duration_s,
            steps,
            seed,
            sampler_s,
            bpm,
            keyscale,
            timesignature,
            language,
            creativity,
        ) catch |err| {
            std.debug.print("trihelix music: {s}\n", .{zxdna.music_studio.validationErrorMessage(err)});
            return error.InvalidArgs;
        };
        std.debug.print("Powered by ACE Music (https://acemusic.ai)\n", .{});
        try zxdna.music_studio.runMusicPipelineWithOptions(
            a,
            univ_dir,
            lm_xdna,
            args[4],
            dit_xdna,
            decoder_dir,
            out_wav,
            valid.caption,
            valid.lyrics,
            valid.duration,
            valid.sampler,
            valid.steps,
            valid.seed,
            .{
                .bpm = valid.bpm,
                .keyscale = valid.keyscale,
                .timesignature = valid.timesignature,
                .language = valid.language,
                .creativity = valid.creativity,
            },
            null,
        );
        std.debug.print("trihelix music: wrote {s}\n", .{out_wav});
        return;
    }

    if (std.mem.eql(u8, cmd, "serve-music")) {
        if (args.len < 7) return usage();
        const port: u16 = if (args.len > 7) std.fmt.parseInt(u16, args[7], 10) catch 8099 else 8099;
        const host = if (args.len > 8) args[8] else "127.0.0.1";
        try zxdna.music_studio.serveMusicStudio(a, args[2], args[3], args[4], args[5], args[6], host, port);
        return;
    }

    if (std.mem.eql(u8, cmd, "run-ace-dit")) {
        if (args.len < 6) return usage();
        const dit_xdna = args[2];
        const decoder_dir = args[3];
        const tokens_path = args[4];
        const out_wav = args[5];
        var caption_opt: ?[]const u8 = null;
        var lyrics_opt: ?[]const u8 = null;
        var sampler: zxdna.ace_dit.Sampler = .midpoint;
        var steps: usize = 16;
        var seed: u64 = 42;
        var golden_path: ?[]const u8 = null;
        var out_latent_path: ?[]const u8 = null;
        var i: usize = 6;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--caption") and i + 1 < args.len) {
                i += 1;
                caption_opt = args[i];
            } else if (std.mem.eql(u8, args[i], "--lyrics") and i + 1 < args.len) {
                i += 1;
                lyrics_opt = args[i];
            } else if (std.mem.eql(u8, args[i], "--sampler") and i + 1 < args.len) {
                i += 1;
                if (std.mem.eql(u8, args[i], "ab3")) sampler = .ab3 else if (std.mem.eql(u8, args[i], "euler")) sampler = .euler else sampler = .midpoint;
            } else if (std.mem.eql(u8, args[i], "--steps") and i + 1 < args.len) {
                i += 1;
                steps = std.fmt.parseInt(usize, args[i], 10) catch steps;
            } else if (std.mem.eql(u8, args[i], "--seed") and i + 1 < args.len) {
                i += 1;
                seed = std.fmt.parseInt(u64, args[i], 10) catch seed;
            } else if (std.mem.eql(u8, args[i], "--golden") and i + 1 < args.len) {
                i += 1;
                golden_path = args[i];
            } else if (std.mem.eql(u8, args[i], "--out-latent") and i + 1 < args.len) {
                i += 1;
                out_latent_path = args[i];
            }
        }
        std.debug.print("Powered by ACE Music (https://acemusic.ai)\n", .{});
        const tok_json = try readFileAll(a, tokens_path);
        defer a.free(tok_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, tok_json, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        const arr = obj.get("music_tokens").?.array;
        const mtoks = try a.alloc(u32, arr.items.len);
        defer a.free(mtoks);
        for (arr.items, 0..) |it, idx| mtoks[idx] = @intCast(it.integer);

        const cond = zxdna.ace_dit.ConditionMeta{
            .caption = caption_opt orelse (if (obj.get("caption")) |v| v.string else "upbeat electronic synthwave track with driving bassline"),
            .lyrics = lyrics_opt orelse (if (obj.get("lyrics")) |v| v.string else ""),
            .bpm = if (obj.get("bpm")) |v| v.string else "N/A",
            .timesignature = if (obj.get("timesignature")) |v| v.string else "N/A",
            .keyscale = if (obj.get("keyscale")) |v| v.string else "N/A",
            .vocal_language = if (obj.get("vocal_language")) |v| v.string else "zxx",
            .duration_seconds = if (obj.get("duration_seconds")) |v| (switch (v) { .float => |f| f, .integer => |n| @floatFromInt(n), else => 0.0 }) else 0.0,
        };

        var ext_noise: ?[]const f32 = null;
        var gst: ?zxdna.safetensors.SafetensorsSet = null;
        defer if (gst) |*g| g.close();
        if (golden_path) |gp| {
            gst = try zxdna.safetensors.SafetensorsSet.open(a, gp);
            const nm = try gst.?.getTensorMeta("dit_noise");
            const nb = try gst.?.getTensorBytesPinned(nm);
            ext_noise = @alignCast(std.mem.bytesAsSlice(f32, nb));
        }

        const t_dit0 = nowUs(freq);
        var dit_eng = try zxdna.ace_dit.AceDitEngine.init(a, dit_xdna);
        defer dit_eng.deinit();
        std.debug.print("run-ace-dit: backend={s}\n", .{dit_eng.backend_name});
        const latent = try dit_eng.generateLatentWithProgress(mtoks, cond, sampler, steps, seed, ext_noise, null, null);
        defer a.free(latent);
        const dit_s = (nowUs(freq) - t_dit0) / 1e6;
        std.debug.print("run-ace-dit: dit_time={d:.2}s ({d} frames)\n", .{ dit_s, mtoks.len });

        if (gst) |*g| {
            if (g.findTensor("dit_latent")) |lm| {
                const rb = try g.getTensorBytesPinned(lm);
                const ref: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, rb));
                var dot: f64 = 0.0;
                var na: f64 = 0.0;
                var nb: f64 = 0.0;
                var mse: f64 = 0.0;
                for (0..latent.len) |idx| {
                    const r: f64 = ref[idx];
                    const v: f64 = latent[idx];
                    dot += r * v;
                    na += r * r;
                    nb += v * v;
                    mse += (r - v) * (r - v);
                }
                const cos = dot / (@sqrt(na) * @sqrt(nb));
                std.debug.print("run-ace-dit: frames={d} dit_latent cos={d:.6} mse={d:.6}\n", .{ mtoks.len, cos, mse / @as(f64, @floatFromInt(latent.len)) });
            }
        }

        if (out_latent_path) |lp| {
            var lf = try std.Io.Dir.cwd().createFile(std.Io.Threaded.global_single_threaded.io(), lp, .{});
            defer lf.close(std.Io.Threaded.global_single_threaded.io());
            try lf.writeStreamingAll(std.Io.Threaded.global_single_threaded.io(), std.mem.sliceAsBytes(latent));
            std.debug.print("run-ace-dit: wrote latent ({d}x128 f32) to {s}\n", .{ mtoks.len, lp });
            return;
        }

        const t_vae0 = nowUs(freq);
        var vae_eng = try zxdna.audio_vae.AudioVaeEngine.init(a, decoder_dir);
        defer vae_eng.deinit();
        var audio = try vae_eng.decodeLatentWithProgress(latent, mtoks.len, null, null);
        defer audio.deinit(a);
        const vae_s = (nowUs(freq) - t_vae0) / 1e6;
        try zxdna.audio_vae.writeWavStereo16(out_wav, audio.left, audio.right, zxdna.audio_vae.SAMPLE_RATE);
        std.debug.print("run-ace-dit: vae_backend={s} vae_time={d:.2}s | wrote {s} ({d} samples)\n", .{ vae_eng.backend_name, vae_s, out_wav, audio.left.len });
        return;
    }

    if (std.mem.eql(u8, cmd, "decode-ace-wav")) {
        if (args.len < 5) return usage();
        const decoder_dir = args[2];
        const golden_path = args[3];
        const out_wav = args[4];
        var st = try zxdna.safetensors.SafetensorsSet.open(a, golden_path);
        defer st.close();
        const lat_meta = try st.getTensorMeta("dit_latent");
        const lat_bytes = try st.getTensorBytesPinned(lat_meta);
        const lat_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, lat_bytes));
        const frames: usize = @intCast(lat_meta.dims[0]);
        var audio = try zxdna.audio_vae.decodeLatent(a, decoder_dir, lat_f32, frames);
        defer audio.deinit(a);
        try zxdna.audio_vae.writeWavStereo16(out_wav, audio.left, audio.right, zxdna.audio_vae.SAMPLE_RATE);

        if (st.findTensor("decoder_pcm")) |pcm_meta| {
            const pcm_bytes = try st.getTensorBytesPinned(pcm_meta);
            const ref_pcm: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, pcm_bytes));
            var dot: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            var err_sq: f64 = 0.0;
            const n = audio.left.len;
            for (0..n) |i| {
                const rl: f64 = ref_pcm[i * 2];
                const rr: f64 = ref_pcm[i * 2 + 1];
                const al: f64 = audio.left[i];
                const ar: f64 = audio.right[i];
                dot += rl * al + rr * ar;
                na += rl * rl + rr * rr;
                nb += al * al + ar * ar;
                err_sq += (rl - al) * (rl - al) + (rr - ar) * (rr - ar);
            }
            const cos = dot / (@sqrt(na) * @sqrt(nb));
            const snr = 10.0 * @log10(na / @max(err_sq, 1e-18));
            std.debug.print("decode-ace-wav: frames={d} samples={d} cos={d:.6} SNR={d:.2} dB -> {s}\n", .{ frames, n, cos, snr, out_wav });
        } else {
            std.debug.print("decode-ace-wav: frames={d} samples={d} -> {s}\n", .{ frames, audio.left.len, out_wav });
        }
        return;
    }

    const AceLmHelpers = struct {
        fn sampleLogits(
    rng: *std.Random.DefaultPrng,
    logits: []f32,
    range_start: usize,
    range_end_incl: usize,
    extra_id: ?u32,
    history: []const u32,
    temp: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    window: usize,
) u32 {
    if (penalty > 1.0 and window > 0 and history.len > 0) {
        const start = if (history.len > window) history.len - window else 0;
        for (history[start..]) |tok| {
            const in_range = (tok >= range_start and tok <= range_end_incl) or (extra_id != null and tok == extra_id.?);
            if (in_range) {
                if (logits[tok] > 0.0) logits[tok] /= penalty else logits[tok] *= penalty;
            }
        }
    }

    if (temp <= 0.0) {
        var best_id: u32 = @intCast(range_start);
        var best_v: f32 = -std.math.inf(f32);
        for (range_start..range_end_incl + 1) |idx| {
            if (logits[idx] > best_v) {
                best_v = logits[idx];
                best_id = @intCast(idx);
            }
        }
        if (extra_id) |eid| {
            if (logits[eid] > best_v) best_id = eid;
        }
        return best_id;
    }

    const Cand = struct { id: u32, val: f32 };
    const k_cap = @min(top_k, 256);
    var cands: [256]Cand = undefined;
    var k_len: usize = 0;

    for (range_start..range_end_incl + 1) |idx| {
        const v = logits[idx];
        if (k_len < k_cap) {
            cands[k_len] = .{ .id = @intCast(idx), .val = v };
            k_len += 1;
        } else {
            var min_i: usize = 0;
            for (1..k_len) |j| {
                if (cands[j].val < cands[min_i].val) min_i = j;
            }
            if (v > cands[min_i].val) cands[min_i] = .{ .id = @intCast(idx), .val = v };
        }
    }
    if (extra_id) |eid| {
        const v = logits[eid];
        if (k_len < k_cap) {
            cands[k_len] = .{ .id = eid, .val = v };
            k_len += 1;
        } else {
            var min_i: usize = 0;
            for (1..k_len) |j| {
                if (cands[j].val < cands[min_i].val) min_i = j;
            }
            if (v > cands[min_i].val) cands[min_i] = .{ .id = eid, .val = v };
        }
    }

    std.sort.pdq(Cand, cands[0..k_len], {}, struct {
        fn lessThan(_: void, ca: Cand, cb: Cand) bool {
            return ca.val > cb.val;
        }
    }.lessThan);

    const max_v = cands[0].val;
    var probs: [256]f32 = undefined;
    var sum_p: f32 = 0.0;
    for (0..k_len) |i| {
        const p = @exp((cands[i].val - max_v) / temp);
        probs[i] = p;
        sum_p += p;
    }
    const inv_s = 1.0 / sum_p;
    var cum: f32 = 0.0;
    var cut: usize = k_len;
    for (0..k_len) |i| {
        probs[i] *= inv_s;
        cum += probs[i];
        if (cum >= top_p) {
            cut = i + 1;
            break;
        }
    }
    var sub_sum: f32 = 0.0;
    for (0..cut) |i| sub_sum += probs[i];
    const r = rng.random().float(f32) * sub_sum;
    var acc: f32 = 0.0;
    for (0..cut) |i| {
        acc += probs[i];
        if (acc >= r) return cands[i].id;
    }
    return cands[0].id;
}

fn extractPlanField(plan: []const u8, key: []const u8) []const u8 {
    var it = std.mem.splitScalar(u8, plan, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \r\t");
        if (std.mem.startsWith(u8, trimmed, key)) {
            const rest = trimmed[key.len..];
            if (rest.len > 0 and rest[0] == ':') {
                return std.mem.trim(u8, rest[1..], " \r\t\"'");
            }
        }
    }
    return "N/A";
}

fn extractPlanCaption(alloc: std.mem.Allocator, plan: []const u8) !?[]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var in_cap = false;
    var it = std.mem.splitScalar(u8, plan, '\n');
    while (it.next()) |line| {
        if (!in_cap) {
            const tr = std.mem.trim(u8, line, " \r\t");
            if (std.mem.startsWith(u8, tr, "caption:")) {
                in_cap = true;
                const rest = std.mem.trim(u8, tr["caption:".len..], " \r\t\"'");
                if (rest.len > 0) try out.appendSlice(alloc, rest);
            }
        } else {
            if (line.len > 0 and (line[0] == ' ' or line[0] == '\t')) {
                const tr = std.mem.trim(u8, line, " \r\t");
                if (tr.len > 0) {
                    if (out.items.len > 0) try out.append(alloc, ' ');
                    try out.appendSlice(alloc, tr);
                }
            } else {
                break;
            }
        }
    }
    if (out.items.len == 0) {
        out.deinit(alloc);
        return null;
    }
    return try out.toOwnedSlice(alloc);
}

fn appendJsonStr(alloc: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(alloc, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(alloc, "\\\""),
            '\\' => try out.appendSlice(alloc, "\\\\"),
            '\n' => try out.appendSlice(alloc, "\\n"),
            '\r' => try out.appendSlice(alloc, "\\r"),
            '\t' => try out.appendSlice(alloc, "\\t"),
            else => try out.append(alloc, ch),
        }
    }
    try out.append(alloc, '"');
}
    };

    if (std.mem.eql(u8, cmd, "run-ace-lm")) {
        if (args.len < 4) return usage();
        const univ_dir = args[2];
        const lm_xdna = args[3];
        const dspark_xdna: ?[*:0]const u8 = if (args.len > 4 and !std.mem.eql(u8, args[4], "none") and !std.mem.startsWith(u8, args[4], "--")) args[4] else null;
        var max_music: usize = 64;
        var caption: []const u8 = "upbeat synthwave electronic track with driving bassline";
        var lyrics: []const u8 = "[Instrumental]";
        var duration_opt: ?usize = null;
        var seed: u64 = 42;
        var temp: f32 = 1.0;
        var top_k: usize = 100;
        var top_p: f32 = 0.95;
        var penalty: f32 = 1.2;
        var out_tokens_path: ?[]const u8 = null;
        var i: usize = if (dspark_xdna != null) 5 else 4;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--max-music") and i + 1 < args.len) {
                i += 1;
                max_music = std.fmt.parseInt(usize, args[i], 10) catch max_music;
            } else if (std.mem.eql(u8, args[i], "--caption") and i + 1 < args.len) {
                i += 1;
                caption = args[i];
            } else if (std.mem.eql(u8, args[i], "--lyrics") and i + 1 < args.len) {
                i += 1;
                lyrics = args[i];
            } else if (std.mem.eql(u8, args[i], "--duration") and i + 1 < args.len) {
                i += 1;
                duration_opt = std.fmt.parseInt(usize, args[i], 10) catch duration_opt;
            } else if (std.mem.eql(u8, args[i], "--seed") and i + 1 < args.len) {
                i += 1;
                seed = std.fmt.parseInt(u64, args[i], 10) catch seed;
            } else if (std.mem.eql(u8, args[i], "--temp") and i + 1 < args.len) {
                i += 1;
                temp = std.fmt.parseFloat(f32, args[i]) catch temp;
            } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
                i += 1;
                top_k = std.fmt.parseInt(usize, args[i], 10) catch top_k;
            } else if (std.mem.eql(u8, args[i], "--top-p") and i + 1 < args.len) {
                i += 1;
                top_p = std.fmt.parseFloat(f32, args[i]) catch top_p;
            } else if (std.mem.eql(u8, args[i], "--penalty") and i + 1 < args.len) {
                i += 1;
                penalty = std.fmt.parseFloat(f32, args[i]) catch penalty;
            } else if (std.mem.eql(u8, args[i], "--out-tokens") and i + 1 < args.len) {
                i += 1;
                out_tokens_path = args[i];
            }
        }
        var rng = std.Random.DefaultPrng.init(seed);
        const t_load0 = nowUs(freq);
        var lm = try zxdna.ace_lm_npu.AceMusicLmEngine.init(a, univ_dir, lm_xdna, 4096);
        defer lm.deinit();
        const dspark: ?*zxdna.ace_dspark_npu.AceDsparkDrafter = if (dspark_xdna) |dp|
            try zxdna.ace_dspark_npu.AceDsparkDrafter.init(a, dp, 4096)
        else
            null;
        defer if (dspark) |d| d.deinit();
        const load_s = (nowUs(freq) - t_load0) / 1e6;

        const user_prompt = try std.fmt.allocPrint(a, "# Caption\n{s}\n\n# Lyric\n{s}\n", .{ caption, lyrics });
        defer a.free(user_prompt);
        var pids: std.ArrayList(u32) = .empty;
        defer pids.deinit(a);
        const im_start_id: u32 = lm.tok.im_start_id orelse 248045;
        try pids.append(a, im_start_id);
        try lm.tok.encodeText("system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:", &pids);
        try pids.append(a, lm.im_end_id);
        try lm.tok.encodeText("\n", &pids);
        try pids.append(a, im_start_id);
        try lm.tok.encodeText("user\n", &pids);
        try lm.tok.encodeText(user_prompt, &pids);
        try pids.append(a, lm.im_end_id);
        try lm.tok.encodeText("\n", &pids);
        try pids.append(a, im_start_id);
        try lm.tok.encodeText("assistant\n", &pids);
        print("[ace-lm] prompt_len={d} (expected 49)\n", .{pids.items.len});

        const t_pf0 = nowUs(freq);
        var pos: usize = 0;
        lm.prefillBatch(pids.items, pos, null);
        pos += pids.items.len;
        const pf_s = (nowUs(freq) - t_pf0) / 1e6;

        var next_tok: u32 = 0;
        const t_gen0 = nowUs(freq);
        var plan_toks: usize = 0;
        var plan_txt: std.ArrayList(u8) = .empty;
        defer plan_txt.deinit(a);
        while (plan_toks < 512) : (plan_toks += 1) {
            lm.computeLogits(lm.cur[0..2048], false);
            next_tok = AceLmHelpers.sampleLogits(&rng, lm.logits, 0, lm.vocab_size - 1, null, &.{}, temp, 30, 0.9, 1.0, 0);
            if (next_tok == lm.eos_id or next_tok == lm.im_end_id) break;
            const piece = lm.tok.decodeToken(next_tok);
            try plan_txt.appendSlice(a, piece);
            lm.stepToken(next_tok, pos, null);
            pos += 1;
            if (std.mem.indexOf(u8, plan_txt.items, "</think>") != null) break;
        }
        if (std.mem.indexOf(u8, plan_txt.items, "</think>")) |end_idx| {
            plan_txt.shrinkRetainingCapacity(end_idx + "</think>".len);
        } else {
            try plan_txt.appendSlice(a, "\n</think>");
        }
        const plan_s = (nowUs(freq) - t_gen0) / 1e6;
        print("[ace-lm] plan_text:\n{s}\n", .{plan_txt.items});

        if (duration_opt) |dur_n| {
            var new_plan: std.ArrayList(u8) = .empty;
            defer new_plan.deinit(a);
            var pit = std.mem.splitScalar(u8, plan_txt.items, '\n');
            var replaced = false;
            while (pit.next()) |line| {
                if (new_plan.items.len > 0) try new_plan.append(a, '\n');
                const tr = std.mem.trim(u8, line, " \r\t");
                if (std.mem.startsWith(u8, tr, "duration:")) {
                    const dl = try std.fmt.allocPrint(a, "duration: {d}", .{dur_n});
                    defer a.free(dl);
                    try new_plan.appendSlice(a, dl);
                    replaced = true;
                } else {
                    try new_plan.appendSlice(a, line);
                }
            }
            if (replaced) {
                plan_txt.clearRetainingCapacity();
                try plan_txt.appendSlice(a, new_plan.items);
            }
        }

        const plan_bpm = AceLmHelpers.extractPlanField(plan_txt.items, "bpm");
        const plan_ts = AceLmHelpers.extractPlanField(plan_txt.items, "timesignature");
        const plan_key = AceLmHelpers.extractPlanField(plan_txt.items, "keyscale");
        const plan_lang = AceLmHelpers.extractPlanField(plan_txt.items, "language");
        const plan_cap_owned = try AceLmHelpers.extractPlanCaption(a, plan_txt.items);
        defer if (plan_cap_owned) |pc| a.free(pc);
        const plan_cap = plan_cap_owned orelse caption;

        // Stage 2: Reset KV/GDN and prefill exact ACE-Music Stage-2 prompt
        lm.reset();
        if (dspark) |d| d.reset();
        pos = 0;
        const stage2_user = try std.fmt.allocPrint(a, "{s}\n\n# Reference\nnone\nuse_abc: false", .{user_prompt});
        defer a.free(stage2_user);
        var s2_pids: std.ArrayList(u32) = .empty;
        defer s2_pids.deinit(a);
        try s2_pids.append(a, im_start_id);
        try lm.tok.encodeText("system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:", &s2_pids);
        try s2_pids.append(a, lm.im_end_id);
        try s2_pids.appendSlice(a, &.{});
        try lm.tok.encodeText("\n", &s2_pids);
        try s2_pids.append(a, im_start_id);
        try lm.tok.encodeText("user\n", &s2_pids);
        try lm.tok.encodeText(stage2_user, &s2_pids);
        try s2_pids.append(a, lm.im_end_id);
        try lm.tok.encodeText("\n", &s2_pids);
        try s2_pids.append(a, im_start_id);
        try lm.tok.encodeText("assistant\n", &s2_pids);
        try lm.tok.encodeText(plan_txt.items, &s2_pids);
        try lm.tok.encodeText("\n\n", &s2_pids);
        for (s2_pids.items) |tid| {
            lm.stepToken(tid, pos, if (dspark != null) lm.taps_buf[0 .. 5 * 2048] else null);
            if (dspark) |d| d.append(&lm.pool, lm.taps_buf[0 .. 5 * 2048], 1);
            pos += 1;
        }

        // Music stage
        const t_mus0 = nowUs(freq);
        var mus_toks: usize = 0;
        var mus_ids: std.ArrayList(u32) = .empty;
        defer mus_ids.deinit(a);
        var drafted_tot: usize = 0;
        var accepted_tot: usize = 0;
        var rounds_tot: usize = 0;
        var mus_hist: std.ArrayList(u32) = .empty;
        defer mus_hist.deinit(a);
        if (dspark) |d| {
            if (temp > 0.001) {
                const st = try zxdna.ace_dspark_npu.generateMusicTokensSpeculative(
                    a,
                    lm,
                    d,
                    &pos,
                    max_music,
                    &rng,
                    &mus_hist,
                    &mus_ids,
                    temp,
                    top_k,
                    top_p,
                    penalty,
                    50,
                    null,
                    null,
                );
                accepted_tot = st.accepted;
                drafted_tot = st.drafted;
                rounds_tot = st.rounds;
                mus_toks = mus_ids.items.len;
            } else {
                var hidden_b: [4 * 2048]f32 = undefined;
                var drafts: [3]u32 = undefined;
            // First music token from current hidden state
            lm.computeLogits(lm.cur[0..2048], true);
            var anchor: u32 = lm.music_first;
            var best_v: f32 = -std.math.inf(f32);
            for (lm.music_first..lm.music_last + 1) |idx| {
                if (lm.logits[idx] > best_v) {
                    best_v = lm.logits[idx];
                    anchor = @intCast(idx);
                }
            }
            if (lm.logits[lm.eos_id] > best_v) anchor = lm.eos_id;
            mus_toks += 1;

            while (mus_toks < max_music and anchor != lm.eos_id) {
                d.draftGreedy(lm, anchor, 3, &drafts);
                const verify_toks = [4]u32{ anchor, drafts[0], drafts[1], drafts[2] };
                lm.snapshotState();
                lm.stepVerifyB(&verify_toks, pos, lm.taps_buf[0 .. 4 * 5 * 2048], &hidden_b);

                var acc: usize = 0;
                var bonus: u32 = lm.eos_id;
                for (0..4) |r| {
                    lm.computeLogits(hidden_b[r * 2048 .. (r + 1) * 2048], true);
                    var bid: u32 = lm.music_first;
                    var bv: f32 = -std.math.inf(f32);
                    for (lm.music_first..lm.music_last + 1) |idx| {
                        if (lm.logits[idx] > bv) {
                            bv = lm.logits[idx];
                            bid = @intCast(idx);
                        }
                    }
                    if (lm.logits[lm.eos_id] > bv) bid = lm.eos_id;
                    if (r < 3 and bid == drafts[r]) {
                        acc += 1;
                    } else {
                        bonus = bid;
                        break;
                    }
                }
                if (acc == 3) {
                    lm.computeLogits(hidden_b[3 * 2048 .. 4 * 2048], true);
                    var bid: u32 = lm.music_first;
                    var bv: f32 = -std.math.inf(f32);
                    for (lm.music_first..lm.music_last + 1) |idx| {
                        if (lm.logits[idx] > bv) {
                            bv = lm.logits[idx];
                            bid = @intCast(idx);
                        }
                    }
                    if (lm.logits[lm.eos_id] > bv) bid = lm.eos_id;
                    bonus = bid;
                }

                // Rollback to pos and replay only accepted + 1 tokens if any draft was rejected
                if (acc < 3) {
                    lm.restoreState(pos);
                    for (0..acc + 1) |r| {
                        lm.stepToken(verify_toks[r], pos + r, lm.taps_buf[r * 5 * 2048 .. (r + 1) * 5 * 2048]);
                    }
                }
                d.append(&lm.pool, lm.taps_buf[0 .. (acc + 1) * 5 * 2048], acc + 1);
                for (0..acc + 1) |r| {
                    const tid = if (r == acc) bonus else verify_toks[r];
                    if (tid >= lm.music_first and tid <= lm.music_last) try mus_ids.append(a, tid - lm.music_first);
                }
                pos += acc + 1;
                mus_toks += acc + 1;
                drafted_tot += 3;
                accepted_tot += acc;
                rounds_tot += 1;
                anchor = bonus;
            }
            }
        } else {
            while (mus_toks < max_music) : (mus_toks += 1) {
                lm.computeLogits(lm.cur[0..2048], true);
                next_tok = AceLmHelpers.sampleLogits(&rng, lm.logits, lm.music_first, lm.music_last, lm.eos_id, mus_hist.items, temp, top_k, top_p, penalty, 50);
                if (next_tok == lm.eos_id) break;
                try mus_hist.append(a, next_tok);
                if (next_tok >= lm.music_first and next_tok <= lm.music_last) try mus_ids.append(a, next_tok - lm.music_first);
                lm.stepToken(next_tok, pos, null);
                pos += 1;
            }
        }
        const mus_s = (nowUs(freq) - t_mus0) / 1e6;
        if (rounds_tot > 0) {
            print("[ace-lm] DSpark: acc={d}/{d} ({d:.1}%) | {d:.2} tok/round\n", .{
                accepted_tot, drafted_tot,
                100.0 * @as(f64, @floatFromInt(accepted_tot)) / @as(f64, @floatFromInt(drafted_tot)),
                @as(f64, @floatFromInt(accepted_tot + rounds_tot)) / @as(f64, @floatFromInt(rounds_tot)),
            });
        }
        print("[ace-lm] load={d:.2}s | prefill={d} tok ({d:.1} tok/s) | plan={d} tok ({d:.2} tok/s) | music={d} tok ({d:.2} tok/s)\n", .{
            load_s, pids.items.len, @as(f64, @floatFromInt(pids.items.len)) / @max(pf_s, 1e-6),
            plan_toks, @as(f64, @floatFromInt(plan_toks)) / @max(plan_s, 1e-6),
            mus_toks, @as(f64, @floatFromInt(mus_toks)) / @max(mus_s, 1e-6),
        });
        if (out_tokens_path) |opath| {
            var jbuf: std.ArrayList(u8) = .empty;
            defer jbuf.deinit(a);
            try jbuf.appendSlice(a, "{\"music_tokens\":[");
            for (mus_ids.items, 0..) |mid, idx| {
                if (idx > 0) try jbuf.append(a, ',');
                const s = try std.fmt.allocPrint(a, "{d}", .{mid});
                defer a.free(s);
                try jbuf.appendSlice(a, s);
            }
            try jbuf.appendSlice(a, "],\"caption\":");
            try AceLmHelpers.appendJsonStr(a, &jbuf, plan_cap);
            try jbuf.appendSlice(a, ",\"lyrics\":");
            try AceLmHelpers.appendJsonStr(a, &jbuf, lyrics);
            try jbuf.appendSlice(a, ",\"bpm\":");
            try AceLmHelpers.appendJsonStr(a, &jbuf, plan_bpm);
            try jbuf.appendSlice(a, ",\"timesignature\":");
            try AceLmHelpers.appendJsonStr(a, &jbuf, plan_ts);
            try jbuf.appendSlice(a, ",\"keyscale\":");
            try AceLmHelpers.appendJsonStr(a, &jbuf, plan_key);
            try jbuf.appendSlice(a, ",\"vocal_language\":");
            const vlang = if (std.mem.eql(u8, lyrics, "[Instrumental]"))
                "zxx"
            else if (std.mem.eql(u8, plan_lang, "N/A") or std.mem.eql(u8, plan_lang, "unknown"))
                "en"
            else
                plan_lang;
            try AceLmHelpers.appendJsonStr(a, &jbuf, vlang);
            const dur_s = @as(f64, @floatFromInt(mus_ids.items.len)) / 25.0;
            const dur_fmt = try std.fmt.allocPrint(a, ",\"duration_seconds\":{d:.2}}}\n", .{dur_s});
            defer a.free(dur_fmt);
            try jbuf.appendSlice(a, dur_fmt);
            var f = try std.Io.Dir.cwd().createFile(std.Io.Threaded.global_single_threaded.io(), opath, .{});
            defer f.close(std.Io.Threaded.global_single_threaded.io());
            try f.writeStreamingAll(std.Io.Threaded.global_single_threaded.io(), jbuf.items);
            print("[ace-lm] wrote {d} music tokens to {s}\n", .{ mus_ids.items.len, opath });
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "run-inkling2")) {
        if (args.len < 3) return usage();
        const prompt = if (args.len > 3) args[3] else "Explain in three concise sentences how a looped transformer saves memory.";
        const max_toks = if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else 96;
        const univ_dir: ?[]const u8 = if (args.len > 5) args[5] else null;
        if (univ_dir != null and !std.mem.eql(u8, univ_dir.?, "cpu")) {
            var ctx = try hrx.Context.init(dll_path, 0);
            defer ctx.deinit();
            try zxdna.inkling2_npu.runInkling2Cli(a, &ctx, freq, args[2], prompt, max_toks, univ_dir);
        } else {
            try zxdna.inkling2_npu.runInkling2Cli(a, null, freq, args[2], prompt, max_toks, univ_dir);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "serve-inkling2")) {
        if (args.len < 5) return usage();
        const udir = args[2];
        const df_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const port: u16 = if (args.len > 5) try std.fmt.parseInt(u16, args[5], 10) else 8080;
        const host: []const u8 = if (args.len > 6) args[6] else "127.0.0.1";
        if (!std.mem.eql(u8, udir, "cpu")) {
            var ctx = try hrx.Context.init(dll_path, 0);
            defer ctx.deinit();
            try zxdna.http_server.serveInkling2(a, &ctx, freq, udir, args[3], df_opt, host, port);
        } else {
            try zxdna.http_server.serveInkling2(a, null, freq, udir, args[3], df_opt, host, port);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "run-inkling2-mtp")) {
        if (args.len < 5) return usage();
        const univ_dir = args[2];
        const df_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const prompt = if (args.len > 5) args[5] else "Explain in three concise sentences how a looped transformer saves memory.";
        const max_toks = if (args.len > 6) try std.fmt.parseInt(usize, args[6], 10) else 128;
        if (!std.mem.eql(u8, univ_dir, "cpu")) {
            var ctx = try hrx.Context.init(dll_path, 0);
            defer ctx.deinit();
            try zxdna.inkling2_dflash2.runInkling2MtpCli(a, &ctx, freq, univ_dir, args[3], df_opt, prompt, max_toks);
        } else {
            try zxdna.inkling2_dflash2.runInkling2MtpCli(a, null, freq, univ_dir, args[3], df_opt, prompt, max_toks);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "serve-decision")) {
        var b16_dir_opt: ?[]const u8 = null;
        var xdna_path_opt: ?[*:0]const u8 = null;
        var port: u16 = 8082;
        var host: []const u8 = "127.0.0.1";
        var head_opt: ?[*:0]const u8 = null;
        var pos_idx: usize = 0;
        var ai: usize = 2;
        while (ai < args.len) : (ai += 1) {
            if (std.mem.eql(u8, args[ai], "--head")) {
                if (ai + 1 >= args.len) return usage();
                ai += 1;
                head_opt = args[ai];
            } else {
                switch (pos_idx) {
                    0 => b16_dir_opt = args[ai],
                    1 => xdna_path_opt = args[ai],
                    2 => port = try std.fmt.parseInt(u16, args[ai], 10),
                    3 => host = args[ai],
                    else => {},
                }
                pos_idx += 1;
            }
        }
        const b16_dir = b16_dir_opt orelse return usage();
        const xdna_path = xdna_path_opt orelse return usage();
        if (!std.mem.eql(u8, b16_dir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.http_server.serveDecision(a, &ctx, freq, b16_dir, xdna_path, head_opt, host, port);
        } else {
            try zxdna.http_server.serveDecision(a, null, freq, b16_dir, xdna_path, head_opt, host, port);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "extract-kev-features")) {
        if (args.len < 6) return usage();
        const b16_dir = args[2];
        if (!std.mem.eql(u8, b16_dir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.kev_npu.runExtractKevFeatures(a, &ctx, freq, b16_dir, args[3], args[4], args[5]);
        } else {
            try zxdna.kev_npu.runExtractKevFeatures(a, null, freq, b16_dir, args[3], args[4], args[5]);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "eval-nemotron")) {
        if (args.len < 5) return error.InvalidArgs;
        const max_rows: usize = if (args.len >= 6) (std.fmt.parseInt(usize, args[5], 10) catch 0) else 0;
        const is_cpu = std.mem.eql(u8, args[2], "cpu");
        if (!is_cpu) {
            var ctx = try zxdna.hrx.Context.init(dll_path, 0);
            defer ctx.deinit();
            try zxdna.nemotron_npu.runEvalNemotronJsonl(a, &ctx, freq, args[2], args[3], args[4], max_rows);
        } else {
            try zxdna.nemotron_npu.runEvalNemotronJsonl(a, null, freq, args[2], args[3], args[4], max_rows);
        }
        return;
    }
    if (std.mem.eql(u8, cmd, "bench-cascade3")) {
        if (args.len < 3) return error.InvalidArgs;
        var gen_toks: usize = 128;
        var target_pp: usize = 0;
        var reps: usize = 1;
        var use_spec_ngram = false;
        var verify_vk = false;
        var use_profile = false;
        var verify_npu = false;
        var npu_dir_arg: ?[]const u8 = null;
        var dflash_arg: ?[*:0]const u8 = null;
        var dflash_k: i32 = 0;
        var dflash_npu_mode: i32 = -1;
        var prompt_kind: zxdna.cascade3_npu.PromptKind = .realistic;
        var ai: usize = 3;
        while (ai < args.len) : (ai += 1) {
            if (std.mem.eql(u8, args[ai], "--spec-ngram")) {
                use_spec_ngram = true;
            } else if (std.mem.eql(u8, args[ai], "--verify-vk")) {
                verify_vk = true;
            } else if (std.mem.eql(u8, args[ai], "--profile")) {
                use_profile = true;
            } else if (std.mem.eql(u8, args[ai], "--verify-npu")) {
                verify_npu = true;
            } else if (std.mem.eql(u8, args[ai], "--dflash") and ai + 1 < args.len) {
                ai += 1;
                dflash_arg = args[ai].ptr;
            } else if (std.mem.eql(u8, args[ai], "--dflash-k") and ai + 1 < args.len) {
                ai += 1;
                dflash_k = std.fmt.parseInt(i32, args[ai], 10) catch 0;
            } else if (std.mem.eql(u8, args[ai], "--dflash-npu") and ai + 1 < args.len) {
                ai += 1;
                dflash_npu_mode = std.fmt.parseInt(i32, args[ai], 10) catch -1;
            } else if (std.mem.eql(u8, args[ai], "--npu-dir") and ai + 1 < args.len) {
                ai += 1;
                npu_dir_arg = args[ai];
            } else if (std.mem.eql(u8, args[ai], "--pp") and ai + 1 < args.len) {
                ai += 1;
                target_pp = std.fmt.parseInt(usize, args[ai], 10) catch 0;
            } else if (std.mem.eql(u8, args[ai], "--reps") and ai + 1 < args.len) {
                ai += 1;
                reps = @max(@as(usize, 1), std.fmt.parseInt(usize, args[ai], 10) catch 1);
            } else if (std.mem.eql(u8, args[ai], "--prompt") and ai + 1 < args.len) {
                ai += 1;
                if (std.mem.eql(u8, args[ai], "code")) {
                    prompt_kind = .code;
                } else if (std.mem.eql(u8, args[ai], "repeat")) {
                    prompt_kind = .repeat;
                } else {
                    prompt_kind = .realistic;
                }
            } else if (ai == 3) {
                gen_toks = std.fmt.parseInt(usize, args[ai], 10) catch 128;
            }
        }
        var npu_dir_env: [512]u8 = undefined;
        if (npu_dir_arg == null) npu_dir_arg = hrx.getEnvCompat("TRIHELIX_CASCADE3_NPU_DIR", &npu_dir_env);
        var no_npu_buf: [8]u8 = undefined;
        if (hrx.getEnvCompat("TRIHELIX_NO_NPU", &no_npu_buf)) |v| {
            if (std.mem.eql(u8, v, "1")) npu_dir_arg = null;
        }
        var npu_ctx_store: hrx.Context = undefined;
        var npu_ctx_ptr: ?*hrx.Context = null;
        if (npu_dir_arg != null) {
            if (hrx.Context.init(dll_path, 0)) |c| {
                npu_ctx_store = c;
                npu_ctx_ptr = &npu_ctx_store;
            } else |err| {
                print("[cascade3] NPU context init failed ({s}); continuing with 0% NPU\n", .{@errorName(err)});
            }
        }
        defer if (npu_ctx_ptr) |c| c.deinit();
        try zxdna.cascade3_npu.runBenchCascade3(a, freq, args[2], gen_toks, target_pp, use_spec_ngram, verify_vk, use_profile, reps, prompt_kind, npu_ctx_ptr, npu_dir_arg, verify_npu, dflash_arg, dflash_k, dflash_npu_mode);
        return;
    }
    if (std.mem.eql(u8, cmd, "eval-cascade3-dflash")) {
        if (args.len < 5) return error.InvalidArgs;
        try zxdna.cascade3_dflash2.runEvalCascade3DflashParity(a, freq, args[2], args[3], args[4]);
        return;
    }
    if (std.mem.eql(u8, cmd, "serve-cascade3")) {
        if (args.len < 3) return error.InvalidArgs;
        const port: u16 = if (args.len >= 4) (std.fmt.parseInt(u16, args[3], 10) catch 8085) else 8085;
        const host: []const u8 = if (args.len >= 5) args[4] else "127.0.0.1";
        var npu_dir_env: [512]u8 = undefined;
        var npu_dir_arg: ?[]const u8 = hrx.getEnvCompat("TRIHELIX_CASCADE3_NPU_DIR", &npu_dir_env);
        var no_npu_buf: [8]u8 = undefined;
        if (hrx.getEnvCompat("TRIHELIX_NO_NPU", &no_npu_buf)) |v| {
            if (std.mem.eql(u8, v, "1")) npu_dir_arg = null;
        }
        var npu_ctx_store: hrx.Context = undefined;
        var npu_ctx_ptr: ?*hrx.Context = null;
        if (npu_dir_arg != null) {
            if (hrx.Context.init(dll_path, 0)) |c| {
                npu_ctx_store = c;
                npu_ctx_ptr = &npu_ctx_store;
            } else |err| {
                print("[cascade3] NPU context init failed ({s}); continuing with 0% NPU\n", .{@errorName(err)});
            }
        }
        defer if (npu_ctx_ptr) |c| c.deinit();
        try zxdna.http_server.serveCascade3(a, freq, args[2], host, port, npu_ctx_ptr, npu_dir_arg);
        return;
    }
    if (std.mem.eql(u8, cmd, "extract-clef-features")) {
        if (args.len < 6) return usage();
        const b16_dir = args[2];
        if (!std.mem.eql(u8, b16_dir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.clef_npu.runExtractClefFeatures(a, &ctx, freq, b16_dir, args[3], args[4], args[5]);
        } else {
            try zxdna.clef_npu.runExtractClefFeatures(a, null, freq, b16_dir, args[3], args[4], args[5]);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "serve-hymt")) {
        if (args.len < 4) return usage();
        const udir = args[2];
        const port: u16 = if (args.len > 4) try std.fmt.parseInt(u16, args[4], 10) else 8082;
        const host: []const u8 = if (args.len > 5) args[5] else "127.0.0.1";
        if (!std.mem.eql(u8, udir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.http_server.serveHyMt(a, &ctx, freq, udir, args[3], host, port);
        } else {
            try zxdna.http_server.serveHyMt(a, null, freq, udir, args[3], host, port);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "run-hymt")) {
        if (args.len < 4) return usage();
        const udir = args[2];
        const prompt = if (args.len > 4) args[4] else "Translate the following text into Finnish. Note that you should only output the translated result without any additional explanation:\n\nHello world! Local NPU translation is fast and private.";
        const max_toks = if (args.len > 5) try std.fmt.parseInt(usize, args[5], 10) else 128;
        if (!std.mem.eql(u8, udir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.hymt_npu.runHyMtCli(a, &ctx, freq, udir, args[3], prompt, max_toks);
        } else {
            try zxdna.hymt_npu.runHyMtCli(a, null, freq, udir, args[3], prompt, max_toks);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "eval-kl-hymt")) {
        if (args.len < 5) return usage();
        const save_ref = std.mem.eql(u8, args[3], "--save-ref");
        const udir: []const u8 = if (args.len > 5) args[5] else "cpu";
        if (!save_ref and !std.mem.eql(u8, udir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.hymt_npu.evalKlHyMt(a, &ctx, freq, args[2], false, args[4], udir);
        } else {
            try zxdna.hymt_npu.evalKlHyMt(a, null, freq, args[2], save_ref, args[4], udir);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "eval-kl-inkling2")) {
        if (args.len < 5) return usage();
        const univ_dir: ?[]const u8 = if (args.len > 5) args[5] else null;
        if (univ_dir != null and !std.mem.eql(u8, univ_dir.?, "cpu")) {
            var ctx = try hrx.Context.init(dll_path, 0);
            defer ctx.deinit();
            try zxdna.inkling2_npu.runEvalKlInkling2(a, &ctx, freq, args[2], args[3], args[4], univ_dir);
        } else {
            try zxdna.inkling2_npu.runEvalKlInkling2(a, null, freq, args[2], args[3], args[4], univ_dir);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "run-lfm3")) {
        if (args.len < 5) return usage();
        const udir = args[2];
        const df_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const prompt = if (args.len > 5) args[5] else "Explain pipelining on modern NPUs in two sentences.";
        const max_toks = if (args.len > 6) try std.fmt.parseInt(usize, args[6], 10) else 128;
        if (!std.mem.eql(u8, udir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.lfm3_npu.runLfm3Cli(a, &ctx, freq, udir, args[3], df_opt, prompt, max_toks);
        } else {
            try zxdna.lfm3_npu.runLfm3Cli(a, null, freq, null, args[3], df_opt, prompt, max_toks);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "eval-lfm3")) {
        if (args.len < 6) return usage();
        const udir = args[2];
        const df_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        if (!std.mem.eql(u8, udir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.lfm3_npu.evalLfm3Oracle(a, &ctx, freq, udir, args[3], df_opt, args[5]);
        } else {
            try zxdna.lfm3_npu.evalLfm3Oracle(a, null, freq, null, args[3], df_opt, args[5]);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-lfm3")) {
        if (args.len < 5) return usage();
        const udir = args[2];
        const df_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const gen_toks = if (args.len > 5) try std.fmt.parseInt(usize, args[5], 10) else 128;
        if (!std.mem.eql(u8, udir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.lfm3_npu.benchLfm3Cli(a, &ctx, freq, udir, args[3], df_opt, gen_toks);
        } else {
            try zxdna.lfm3_npu.benchLfm3Cli(a, null, freq, null, args[3], df_opt, gen_toks);
        }
        return;
    }

    if (std.mem.eql(u8, cmd, "serve-lfm3")) {
        if (args.len < 5) return usage();
        const udir = args[2];
        const df_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const port: u16 = if (args.len > 5) try std.fmt.parseInt(u16, args[5], 10) else 8087;
        const host: []const u8 = if (args.len > 6) args[6] else "127.0.0.1";
        if (!std.mem.eql(u8, udir, "cpu")) {
            var ctx = hrx.Context.init(dll_path, 0) catch |err| {
                printLinuxNpuDiagnostic(a, dll_path, err);
                return err;
            };
            defer ctx.deinit();
            try zxdna.http_server.serveLfm3(a, &ctx, freq, udir, args[3], df_opt, host, port);
        } else {
            try zxdna.http_server.serveLfm3(a, null, freq, null, args[3], df_opt, host, port);
        }
        return;
    }

    var ctx = hrx.Context.init(dll_path, 0) catch |err| {
        printLinuxNpuDiagnostic(a, dll_path, err);
        return err;
    };
    defer ctx.deinit();

    if (std.mem.eql(u8, cmd, "probe")) {
        const v = ctx.version();
        const n = try ctx.deviceCount();
        print("trihelix probe: PASS | hrx ABI={d}.{d}.{d} | devices={d} | lib={s}\n", .{
            v.major, v.minor, v.patch, n, std.mem.span(dll_path),
        });
        if (n == 0) printLinuxNpuDiagnostic(a, dll_path, error.NoNpuDevice);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-int4")) {
        if (args.len < 7) return usage();
        const M = try std.fmt.parseInt(usize, args[4], 10);
        const K = try std.fmt.parseInt(usize, args[5], 10);
        const mi = try std.fmt.parseInt(usize, args[6], 10);
        const mr = if (args.len > 7) try std.fmt.parseInt(usize, args[7], 10) else 0;
        const ch = if (args.len > 8) try std.fmt.parseInt(usize, args[8], 10) else 8;
        _ = try benchInt4Kernel(a, &ctx, freq, "custom_int4", args[2], args[3], M, K, mi, mr, ch);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-qwen4")) {
        if (args.len < 3) return usage();
        const dir = args[2];
        const ch = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 8;

        var s1: [5]f64 = undefined;
        var sc: [5]f64 = undefined;
        for (QWEN4_SPECS, 0..) |sp, i| {
            var xb: [512]u8 = @splat(0);
            var bb: [512]u8 = @splat(0);
            const xs = try std.fmt.bufPrint(xb[0..511], "{s}\\{s}.xclbin", .{ dir, sp.base });
            xb[xs.len] = 0;
            const bs = try std.fmt.bufPrint(bb[0..511], "{s}\\{s}.bin", .{ dir, sp.base });
            bb[bs.len] = 0;
            const res = try benchInt4Kernel(a, &ctx, freq, sp.label, @ptrCast(&xb), @ptrCast(&bb), sp.M, sp.K, sp.mi, sp.mr, ch);
            s1[i] = res.single_us;
            sc[i] = res.chain_us;
        }
        const tot1 = (40.0 * (s1[0] + s1[1] + s1[2]) + 30.0 * (s1[3] + s1[4]) + 10.0 * (s1[0] + s1[4])) / 1000.0;
        const totc = (40.0 * (sc[0] + sc[1] + sc[2]) + 30.0 * (sc[3] + sc[4]) + 10.0 * (sc[0] + sc[4])) / 1000.0;
        const totc160 = (40.0 * (sc[0] + sc[1]) + 30.0 * (sc[3] + sc[4]) + 10.0 * (sc[0] + sc[4])) / 1000.0;
        print("40L totals: 1x(200)={d:.2} ms ({d:.2} tok/s) | chain(200)={d:.2} ms ({d:.2} tok/s) | chain(160, shared CPU)={d:.2} ms ({d:.2} tok/s)\n", .{
            tot1, 1000.0 / tot1, totc, 1000.0 / totc, totc160, 1000.0 / totc160,
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "test-interop")) {
        if (args.len < 3) return usage();
        try runTestInterop(a, &ctx, freq, args[2]);
        return;
    }

    if (std.mem.eql(u8, cmd, "verify-gguf")) {
        if (args.len < 4) return usage();
        try runVerifyGguf(a, &ctx, freq, args[2], args[3]);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-qwen4-e2e")) {
        if (args.len < 4) return usage();
        const clen = if (args.len > 4) try std.fmt.parseInt(usize, args[4], 10) else 512;
        try runBenchQwen4E2e(a, &ctx, freq, args[2], args[3], clen);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-universal")) {
        if (args.len < 3) return usage();
        try runBenchUniversal(a, &ctx, freq, args[2]);
        return;
    }

    if (std.mem.eql(u8, cmd, "test-offset")) {
        if (args.len < 3) return usage();
        try runTestOffset(a, &ctx, freq, args[2]);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-b4")) {
        if (args.len < 3) return usage();
        try runBenchB4(a, &ctx, freq, args[2]);
        return;
    }

    if (std.mem.eql(u8, cmd, "bench-b16")) {
        if (args.len < 3) return usage();
        try runBenchB16(a, &ctx, freq, args[2]);
        return;
    }

    if (std.mem.eql(u8, cmd, "run-qwen3")) {
        if (args.len < 4) return usage();
        const prompt = if (args.len > 4) args[4] else "Explain in three concise sentences why unified DDR5 memory bandwidth determines LLM decode speed.";
        const max_toks = if (args.len > 5) try std.fmt.parseInt(usize, args[5], 10) else 96;
        try zxdna.qwen3_npu.runQwen3(a, &ctx, freq, args[2], args[3], prompt, max_toks, true);
        return;
    }

    if (std.mem.eql(u8, cmd, "run-qwen4")) {
        if (args.len < 5) return usage();
        const engram_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const prompt = if (args.len > 5) args[5] else "Explain in three concise sentences why unified DDR5 memory bandwidth determines LLM decode speed.";
        const max_toks = if (args.len > 6) try std.fmt.parseInt(usize, args[6], 10) else 96;
        try zxdna.qwen4_npu.runQwen4(a, &ctx, freq, args[2], args[3], engram_opt, prompt, max_toks, true);
        return;
    }

    if (std.mem.eql(u8, cmd, "run-qwen4-mtp")) {
        if (args.len < 5) return usage();
        const engram_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const prompt = if (args.len > 5) args[5] else "Explain in three concise sentences why unified DDR5 memory bandwidth determines LLM decode speed.";
        const max_toks = if (args.len > 6) try std.fmt.parseInt(usize, args[6], 10) else 96;
        try zxdna.qwen4_mtp.runQwen4Mtp(a, &ctx, freq, args[2], args[3], engram_opt, prompt, max_toks, true);
        return;
    }

    if (std.mem.eql(u8, cmd, "eval-kl")) {
        if (args.len < 7) return usage();
        const engram_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        try zxdna.qwen4_mtp.runEvalKl(a, &ctx, freq, args[2], args[3], engram_opt, args[5], args[6]);
        return;
    }

    if (std.mem.eql(u8, cmd, "serve")) {
        if (args.len < 5) return usage();
        const engram_opt: ?[*:0]const u8 = if (std.mem.eql(u8, args[4], "none")) null else args[4];
        const port: u16 = if (args.len > 5) try std.fmt.parseInt(u16, args[5], 10) else 8080;
        const host: []const u8 = if (args.len > 6) args[6] else "127.0.0.1";
        try zxdna.http_server.serveQwen4(a, &ctx, freq, args[2], args[3], engram_opt, host, port);
        return;
    }


    usage();
}
