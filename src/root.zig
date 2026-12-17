//! `trihelix` — Pure-Zig AMD XDNA 2 (AIE2P) NPU + Tri-Engine LLM Inference Runtime & `.xdna` Forge.

pub const hrx = @import("hrx.zig");
pub const iron_int4 = @import("iron_int4.zig");
pub const gguf = @import("gguf.zig");
pub const xdna_format = @import("xdna_format.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const sampling = @import("sampling.zig");
pub const qwen4_ops = @import("qwen4_ops.zig");
pub const kv_cache = @import("kv_cache.zig");
pub const vk_spv = @import("vk_spv.zig");
pub const vk_gpu = @import("vk_gpu.zig");
pub const qwen3_npu = @import("qwen3_npu.zig");
pub const qwen4_npu = @import("qwen4_npu.zig");
pub const dflash2_npu = @import("dflash2_npu.zig");
pub const qwen4_mtp = @import("qwen4_mtp.zig");
pub const inkling2_npu = @import("inkling2_npu.zig");
pub const inkling2_dflash2 = @import("inkling2_dflash2.zig");
pub const hymt_npu = @import("hymt_npu.zig");
pub const kev_npu = @import("kev_npu.zig");
pub const clef_npu = @import("clef_npu.zig");
pub const http_server = @import("http_server.zig");
pub const quantize_xdna = @import("quantize_xdna.zig");

test {
    _ = hrx;
    _ = iron_int4;
    _ = gguf;
    _ = xdna_format;
    _ = tokenizer;
    _ = sampling;
    _ = qwen4_ops;
    _ = kv_cache;
    _ = vk_spv;
    _ = vk_gpu;
    _ = qwen3_npu;
    _ = qwen4_npu;
    _ = dflash2_npu;
    _ = qwen4_mtp;
    _ = inkling2_npu;
    _ = inkling2_dflash2;
    _ = hymt_npu;
    _ = kev_npu;
    _ = clef_npu;
    _ = http_server;
    _ = quantize_xdna;
}
