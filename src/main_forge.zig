//! `trihelix-forge` — Pure-Zig `.xdna` v1/v2 Quantizer & Inspector for AMD XDNA 2 (AIE2P) NPUs.

const std = @import("std");
const th = @import("trihelix");
const hrx = th.hrx;

fn usage() void {
    const msg =
        \\trihelix-forge — Pure-Zig `.xdna` v1/v2 Quantizer & Inspector (TriHelix v1.0.3)
        \\
        \\Usage:
        \\  trihelix-forge quantize <model.gguf> <output.xdna> [--fast]
        \\      Quantize Qwen4-35B-A3B, Qwen3, Inkling2, Hy-MT, or Kev-4B (auto-detected) into a standalone 4096B-aligned `.xdna` v1/v2 checkpoint
        \\      (default: MSE-optimal BF16 scales; `--fast`: amax/7.5)
        \\
        \\  trihelix-forge quantize-inkling-dflash <dflash2_safetensors_dir> <output.xdna>
        \\      Convert incoai/Inkling-2-Mini-DFlash2 (BF16 Safetensors) into a standalone
        \\      4096B-aligned `.xdna` drafter (`Planar Q8_BF16`)
        \\
        \\  trihelix-forge quantize-dflash <dflash2_safetensors_dir> <output.xdna>
        \\      Convert RadixArk/Qwen4-35B-A3B-Dflash2 (BF16 Safetensors) into a standalone
        \\      4096B-aligned `.xdna` drafter (`Planar Q8_BF16` + 8-bit `Hi4+Lo4` IRON MLPs)
        \\
        \\  trihelix-forge quantize-hgn-drafter <drafter-v1.hgn> <Qwen4-MTP-v1.xdna> [--fast]
        \\      Convert Apache-2.0 `qwen4-35b-a3b-drafter-v1.hgn` (`HGN1` v2) into a standalone
        \\      4096B-aligned 8-bit `.xdna` MTP overlay (`Hi4+Lo4` IRON + `Planar Q8_BF16` + `spec_cost`)
        \\
        \\  trihelix-forge inspect <model.xdna>
        \\      Verify FNV-1a checksum, 4096B alignment, metadata, and per-tensor RMSE/cosine
        \\
    ;
    if (comptime hrx.is_supported) {
        if (hrx.win.GetStdHandle(hrx.win.STD_OUTPUT_HANDLE)) |h| {
            var w: hrx.win.DWORD = 0;
            _ = hrx.win.WriteFile(h, msg.ptr, @intCast(msg.len), &w, null);
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const a = std.heap.c_allocator;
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
        if (comptime hrx.is_supported) {
            if (hrx.win.GetStdHandle(hrx.win.STD_OUTPUT_HANDLE)) |h| {
                const vmsg = "trihelix-forge 1.0.3\n";
                var w: hrx.win.DWORD = 0;
                _ = hrx.win.WriteFile(h, vmsg.ptr, @intCast(vmsg.len), &w, null);
            }
        }
        return;
    }

    var freq: i64 = 1;
    if (comptime hrx.is_supported) _ = hrx.win.QueryPerformanceFrequency(&freq);

    if (std.mem.eql(u8, cmd, "quantize")) {
        if (args.len < 4) return usage();
        const fast = args.len > 4 and std.mem.eql(u8, args[4], "--fast");
        try th.quantize_xdna.runQuantizeAuto(a, freq, args[2], args[3], !fast);
        return;
    }

    if (std.mem.eql(u8, cmd, "quantize-dflash")) {
        if (args.len < 4) return usage();
        const fast = args.len > 4 and std.mem.eql(u8, args[4], "--fast");
        try th.quantize_xdna.runQuantizeDflash2(a, freq, args[2], args[3], !fast);
        return;
    }

    if (std.mem.eql(u8, cmd, "quantize-inkling-dflash")) {
        if (args.len < 4) return usage();
        try th.quantize_xdna.runQuantizeInklingDflash2(a, freq, args[2], args[3]);
        return;
    }

    if (std.mem.eql(u8, cmd, "quantize-hgn-drafter")) {
        if (args.len < 4) return usage();
        const fast = args.len > 4 and std.mem.eql(u8, args[4], "--fast");
        try th.quantize_xdna.runQuantizeHgnDrafter(a, freq, args[2], args[3], !fast);
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) return usage();
        try th.quantize_xdna.runInspectXdna(a, args[2]);
        return;
    }

    usage();
}
