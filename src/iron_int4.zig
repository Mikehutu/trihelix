//! IRON midpoint-8 INT4 + per-32 BF16 scale tile packing, quantization & verification.
//!
//! Format per tile (`m_input * K` elements, `K % 32 == 0`):
//!   `[ m_input * K / 2 nibble bytes ][ (m_input * K / 32) * 2 bytes BF16 scales ]`
//! Each stored nibble `q in 0..15` represents signed value `(q - 8) * scale`.

const std = @import("std");

pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const round = bits + 0x7FFF + ((bits >> 16) & 1);
    return @intCast(round >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn tileBytes(m_input: usize, K: usize) usize {
    const elems = m_input * K;
    return elems / 2 + (elems / 32) * 2;
}

pub fn matrixBytes(M: usize, K: usize) usize {
    return M * (K / 2 + (K / 32) * 2);
}

/// Fill an IRON INT4 weight buffer with constant signed nibble `signed_val` in [-8, 7]
/// and exact BF16 scale `scale_f32` (for deterministic hardware parity self-tests).
pub fn fillConstantTiles(dst: []u8, M: usize, K: usize, m_input: usize, signed_val: i8, scale_f32: f32) void {
    const u4_val: u8 = @intCast(@as(i32, signed_val) + 8);
    const packed_byte: u8 = (u4_val & 0x0F) | ((u4_val & 0x0F) << 4);
    const sc_bf16 = f32ToBf16(scale_f32);

    const tile_elems = m_input * K;
    const tile_nib = tile_elems / 2;
    const tile_sc_u16 = tile_elems / 32;
    const t_bytes = tile_nib + tile_sc_u16 * 2;
    const n_tiles = M / m_input;

    for (0..n_tiles) |t| {
        const base = t * t_bytes;
        @memset(dst[base .. base + tile_nib], packed_byte);
        const sc_ptr: [*]align(1) u16 = @ptrCast(dst.ptr + base + tile_nib);
        for (0..tile_sc_u16) |g| sc_ptr[g] = sc_bf16;
    }
}

/// Quantize one IRON tile (`m_input` contiguous rows of length `K` in `src_f32`)
/// into `dst_tile` (`tileBytes(m_input, K)` bytes).
/// Uses symmetric absmax per 32-element group: `scale = max(|w|) / 7.0`, rounded to BF16,
/// and `q = clamp(round(w / scale_bf16), -8, 7) + 8`.
pub fn quantizeTileF32(src_f32: []const f32, dst_tile: []u8, m_input: usize, K: usize) void {
    const elems = m_input * K;
    const nib_len = elems / 2;
    const n_groups = elems / 32;
    const sc_ptr: [*]align(1) u16 = @ptrCast(dst_tile.ptr + nib_len);

    for (0..n_groups) |g| {
        const base_e = g * 32;
        const base_b = g * 16;

        var amax: f32 = 0.0;
        for (0..32) |i| {
            const a = @abs(src_f32[base_e + i]);
            if (a > amax) amax = a;
        }

        if (amax < 1e-30) {
            sc_ptr[g] = 0;
            // Midpoint-8 zero = nibble 8 -> packed 0x88
            @memset(dst_tile[base_b .. base_b + 16], 0x88);
            continue;
        }

        // Midpoint-8 signed range is [-8, 7]; dividing by 7.5 (clamped to [-8, 7])
        // reduces quantization MSE vs /7.0 on real LLM weight distributions.
        const sc_bf16 = f32ToBf16(amax / 7.5);
        const sc_eff = bf16ToF32(sc_bf16);
        sc_ptr[g] = sc_bf16;
        const inv_sc: f32 = if (sc_eff > 0.0) 1.0 / sc_eff else 0.0;

        for (0..16) |j| {
            const v0 = src_f32[base_e + j * 2] * inv_sc;
            const v1 = src_f32[base_e + j * 2 + 1] * inv_sc;
            const q0: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(v0))), -8, 7) + 8;
            const q1: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(v1))), -8, 7) + 8;
            dst_tile[base_b + j] = @as(u8, @intCast(q0 & 0x0F)) | (@as(u8, @intCast(q1 & 0x0F)) << 4);
        }
    }
}

/// Quantize a full `[M x K]` row-major `f32` matrix into IRON tile format.
pub fn quantizeMatrixF32(src_f32: []const f32, dst: []u8, M: usize, K: usize, m_input: usize) void {
    const t_bytes = tileBytes(m_input, K);
    const t_elems = m_input * K;
    const n_tiles = M / m_input;
    for (0..n_tiles) |t| {
        quantizeTileF32(
            src_f32[t * t_elems .. (t + 1) * t_elems],
            dst[t * t_bytes .. (t + 1) * t_bytes],
            m_input,
            K,
        );
    }
}

/// Dequantize a single IRON tile back to f32 for unit testing / parity checks.
pub fn dequantTile(tile_data: []const u8, elems: usize, out: []f32) void {
    const nib_len = elems / 2;
    const sc_ptr: [*]align(1) const u16 = @ptrCast(tile_data.ptr + nib_len);
    for (0..elems / 32) |g| {
        const sc = bf16ToF32(sc_ptr[g]);
        const base_e = g * 32;
        const base_b = g * 16;
        for (0..16) |j| {
            const b = tile_data[base_b + j];
            const lo: i32 = @as(i32, b & 0x0F) - 8;
            const hi: i32 = @as(i32, b >> 4) - 8;
            out[base_e + j * 2] = @as(f32, @floatFromInt(lo)) * sc;
            out[base_e + j * 2 + 1] = @as(f32, @floatFromInt(hi)) * sc;
        }
    }
}

/// Compute cosine similarity between two f64 vectors (for live silicon parity checks).
pub fn cosineF64(a: []const f64, b: []const f64) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom == 0.0) return 1.0;
    return dot / denom;
}

test "IRON int4 tile pack/dequant roundtrip and byte sizing" {
    try std.testing.expectEqual(@as(usize, 14_155_776), matrixBytes(12288, 2048));
    try std.testing.expectEqual(@as(usize, 10_616_832), matrixBytes(9216, 2048));

    var buf: [36]u8 = undefined; // 1 row x 64 elems -> 32 nibble bytes + 2*2 scale bytes
    fillConstantTiles(&buf, 1, 64, 1, 3, 0.25);
    var out: [64]f32 = undefined;
    dequantTile(&buf, 64, &out);
    for (out) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.75), v, 1e-6);
    }
}

test "IRON int4 quantizeTileF32 cosine > 0.994 on synthetic weights" {
    var src: [256]f32 = undefined;
    for (0..256) |i| {
        const fi: f32 = @floatFromInt(i);
        src[i] = @sin(fi * 0.13) * 0.8 + @cos(fi * 0.37) * 0.4;
    }
    var packed_tile: [144]u8 = undefined; // 256/2 + (256/32)*2 = 128 + 16 = 144
    quantizeTileF32(&src, &packed_tile, 1, 256);

    var recon: [256]f32 = undefined;
    dequantTile(&packed_tile, 256, &recon);

    var a64: [256]f64 = undefined;
    var b64: [256]f64 = undefined;
    for (0..256) |i| {
        a64[i] = src[i];
        b64[i] = recon[i];
    }
    const cos = cosineF64(&a64, &b64);
    try std.testing.expect(cos > 0.994);
}
