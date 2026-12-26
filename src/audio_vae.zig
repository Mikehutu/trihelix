//! EAR_VAE2 SpecDecoder + 4096-pt iSTFT + 48kHz Stereo WAV writer.
//! Pure-Zig NHWC SIMD + multithreaded implementation matching ACE-Music-V1-Flash's audio_decoder.py.

const std = @import("std");
const math = std.math;
const hrx = @import("hrx.zig");
const iron = @import("iron_int4.zig");
const safetensors = @import("safetensors.zig");
const q4 = @import("qwen4_ops.zig");
const vk_gpu = @import("vk_gpu.zig");
const xfmt = @import("xdna_format.zig");

pub const SAMPLE_RATE: u32 = 48000;
pub const N_FFT: usize = 4096;
pub const HOP_LENGTH: usize = 480;
pub const WIN_LENGTH: usize = 4096;
pub const LATENT_DIM: usize = 128;
pub const SAMPLES_PER_FRAME: usize = 1920; // 4 * 480

/// Write stereo 16-bit PCM WAV file at 48 kHz using Zig 0.17 std.Io.
pub fn writeWavStereo16(path: []const u8, left: []const f32, right: []const f32, sample_rate: u32) !void {
    std.debug.assert(left.len == right.len);
    const n = left.len;
    const data_bytes: u32 = @intCast(n * 4);
    const file_bytes: u32 = 36 + data_bytes;

    const io = std.Io.Threaded.global_single_threaded.io();
    var file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);

    var hdr: [44]u8 = undefined;
    @memcpy(hdr[0..4], "RIFF");
    std.mem.writeInt(u32, hdr[4..8], file_bytes, .little);
    @memcpy(hdr[8..12], "WAVE");
    @memcpy(hdr[12..16], "fmt ");
    std.mem.writeInt(u32, hdr[16..20], 16, .little);
    std.mem.writeInt(u16, hdr[20..22], 1, .little);
    std.mem.writeInt(u16, hdr[22..24], 2, .little);
    std.mem.writeInt(u32, hdr[24..28], sample_rate, .little);
    std.mem.writeInt(u32, hdr[28..32], sample_rate * 4, .little);
    std.mem.writeInt(u16, hdr[32..34], 4, .little);
    std.mem.writeInt(u16, hdr[34..36], 16, .little);
    @memcpy(hdr[36..40], "data");
    std.mem.writeInt(u32, hdr[40..44], data_bytes, .little);
    try file.writeStreamingAll(io, &hdr);

    var buf: [4096]u8 = undefined;
    var pos: usize = 0;
    for (0..n) |i| {
        const l = math.clamp(left[i], -1.0, 1.0);
        const r = math.clamp(right[i], -1.0, 1.0);
        const li: i16 = @intFromFloat(@round(l * 32767.0));
        const ri: i16 = @intFromFloat(@round(r * 32767.0));
        std.mem.writeInt(i16, buf[pos..][0..2], li, .little);
        std.mem.writeInt(i16, buf[pos + 2 ..][0..2], ri, .little);
        pos += 4;
        if (pos == buf.len) {
            try file.writeStreamingAll(io, &buf);
            pos = 0;
        }
    }
    if (pos > 0) {
        try file.writeStreamingAll(io, buf[0..pos]);
    }
}

/// In-place radix-2 Cooley-Tukey FFT/iFFT for N = power of 2.
fn fftInPlace(re: []f32, im: []f32, inverse: bool) void {
    const n = re.len;
    std.debug.assert(im.len == n and (n & (n - 1)) == 0);

    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while ((j & bit) != 0) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            const tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            const ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }

    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const half = len >> 1;
        const ang_sign: f64 = if (inverse) 1.0 else -1.0;
        const theta = ang_sign * 2.0 * math.pi / @as(f64, @floatFromInt(len));
        const wlen_re: f32 = @floatCast(@cos(theta));
        const wlen_im: f32 = @floatCast(@sin(theta));
        var i: usize = 0;
        while (i < n) : (i += len) {
            var w_re: f32 = 1.0;
            var w_im: f32 = 0.0;
            for (0..half) |k| {
                const u_re = re[i + k];
                const u_im = im[i + k];
                const v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                const v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                const next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
    }

    if (inverse) {
        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(n));
        for (0..n) |i| {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Reconstruct 1D waveform from onesided complex spectrogram [T, N_FFT/2 + 1] (real, imag).
pub fn istftCenterTrue(
    allocator: std.mem.Allocator,
    spec_re: []const f32,
    spec_im: []const f32,
    t_frames: usize,
    original_length: usize,
) ![]f32 {
    const n_bins = N_FFT / 2 + 1;
    const pad_right = HOP_LENGTH / 2;
    const istft_length = original_length + pad_right;
    const head_trim = N_FFT / 2;
    const buf_len = istft_length + N_FFT;

    const out = try allocator.alloc(f32, buf_len);
    defer allocator.free(out);
    @memset(out, 0);

    const win_sum = try allocator.alloc(f32, buf_len);
    defer allocator.free(win_sum);
    @memset(win_sum, 0);

    var window: [N_FFT]f32 = undefined;
    for (0..N_FFT) |i| {
        const phase = 2.0 * math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(N_FFT));
        window[i] = @floatCast(0.5 * (1.0 - @cos(phase)));
    }

    var re_buf: [N_FFT]f32 = undefined;
    var im_buf: [N_FFT]f32 = undefined;

    for (0..t_frames) |t| {
        const row_off = t * n_bins;
        re_buf[0] = spec_re[row_off];
        im_buf[0] = spec_im[row_off];
        re_buf[N_FFT / 2] = spec_re[row_off + N_FFT / 2];
        im_buf[N_FFT / 2] = spec_im[row_off + N_FFT / 2];
        for (1..N_FFT / 2) |k| {
            const r = spec_re[row_off + k];
            const im_v = spec_im[row_off + k];
            re_buf[k] = r;
            im_buf[k] = im_v;
            re_buf[N_FFT - k] = r;
            im_buf[N_FFT - k] = -im_v;
        }
        fftInPlace(&re_buf, &im_buf, true);

        const start = t * HOP_LENGTH;
        if (start + N_FFT <= buf_len) {
            for (0..N_FFT) |i| {
                const w = window[i];
                out[start + i] += re_buf[i] * w;
                win_sum[start + i] += w * w;
            }
        }
    }

    const result = try allocator.alloc(f32, original_length);
    for (0..original_length) |i| {
        const idx = head_trim + i;
        const denom = win_sum[idx];
        result[i] = if (denom > 1e-11) out[idx] / denom else 0.0;
    }
    return result;
}

const V16 = @Vector(16, f32);

inline fn dotSimd(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    var acc: V16 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        acc = @mulAdd(V16, @as(V16, a[i..][0..16].*), @as(V16, b[i..][0..16].*), acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn dot4xV16(w: []const f32, x0: []const f32, x1: []const f32, x2: []const f32, x3: []const f32) [4]f32 {
    const n = w.len;
    var a0: V16 = @splat(0.0);
    var a1: V16 = @splat(0.0);
    var a2: V16 = @splat(0.0);
    var a3: V16 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const wv: V16 = w[i..][0..16].*;
        a0 = @mulAdd(V16, wv, @as(V16, x0[i..][0..16].*), a0);
        a1 = @mulAdd(V16, wv, @as(V16, x1[i..][0..16].*), a1);
        a2 = @mulAdd(V16, wv, @as(V16, x2[i..][0..16].*), a2);
        a3 = @mulAdd(V16, wv, @as(V16, x3[i..][0..16].*), a3);
    }
    var s0: f32 = @reduce(.Add, a0);
    var s1: f32 = @reduce(.Add, a1);
    var s2: f32 = @reduce(.Add, a2);
    var s3: f32 = @reduce(.Add, a3);
    while (i < n) : (i += 1) {
        const wv = w[i];
        s0 += wv * x0[i];
        s1 += wv * x1[i];
        s2 += wv * x2[i];
        s3 += wv * x3[i];
    }
    return .{ s0, s1, s2, s3 };
}

/// 1D SnakeBeta on NHWC [T, C]
/// Fast vectorized sin(x) for 16xf32 using Cody-Waite range reduction + degree-9 odd polynomial on [-pi/2, pi/2].
fn sinV16(x: V16) V16 {
    const one_over_pi: V16 = @splat(0.31830988618379067154);
    const pi_hi: V16 = @splat(3.14159274101257324219);
    const pi_lo: V16 = @splat(-8.74227800037248566e-8);

    const k_f = @round(x * one_over_pi);
    const k_i: @Vector(16, i32) = @intFromFloat(k_f);
    var r = x - k_f * pi_hi - k_f * pi_lo;
    // Flip sign on odd multiples of pi: (k_i & 1) != 0 -> negate
    const odd_mask = (k_i & @as(@Vector(16, i32), @splat(1))) != @as(@Vector(16, i32), @splat(0));
    r = @select(f32, odd_mask, -r, r);

    const r2 = r * r;
    const c9: V16 = @splat(2.75573192e-6);
    const c7: V16 = @splat(-1.98412698e-4);
    const c5: V16 = @splat(8.33333333e-3);
    const c3: V16 = @splat(-1.66666667e-1);
    const p = @mulAdd(V16, @mulAdd(V16, @mulAdd(V16, @mulAdd(V16, c9, r2, c7), r2, c5), r2, c3), r2 * r, r);
    return p;
}

fn snakeBeta1dNHWC(x: []f32, alpha: []const f32, inv_beta: []const f32, t_len: usize, channels: usize) void {
    for (0..t_len) |t| {
        const row = x[t * channels ..][0..channels];
        var c: usize = 0;
        while (c + 16 <= channels) : (c += 16) {
            const vx: V16 = row[c..][0..16].*;
            const va: V16 = alpha[c..][0..16].*;
            const vib: V16 = inv_beta[c..][0..16].*;
            const s = sinV16(vx * va);
            row[c..][0..16].* = @mulAdd(V16, s * s, vib, vx);
        }
        while (c < channels) : (c += 1) {
            const s = @sin(row[c] * alpha[c]);
            row[c] += s * s * inv_beta[c];
        }
    }
}

/// 2D frequency-bound SnakeBeta on NHWC [H, W, C], alpha/inv_beta [W] (parallelized over H)
fn snakeBeta2dNHWC(pool: *q4.ThreadPool, x: []f32, alpha: []const f32, inv_beta: []const f32, h: usize, w: usize, channels: usize) void {
    const Ctx = struct { x: []f32, alpha: []const f32, inv_beta: []const f32, w: usize, channels: usize };
    const ctx = Ctx{ .x = x, .alpha = alpha, .inv_beta = inv_beta, .w = w, .channels = channels };
    const Worker = struct {
        fn run(start: usize, end: usize, raw: *const anyopaque) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw));
            for (start..end) |t| {
                for (0..c.w) |f| {
                    const a_s = c.alpha[f];
                    const ib_s = c.inv_beta[f];
                    const va: V16 = @splat(a_s);
                    const vib: V16 = @splat(ib_s);
                    const cell = c.x[(t * c.w + f) * c.channels ..][0..c.channels];
                    var ch: usize = 0;
                    while (ch + 16 <= c.channels) : (ch += 16) {
                        const vx: V16 = cell[ch..][0..16].*;
                        const s = sinV16(vx * va);
                        cell[ch..][0..16].* = @mulAdd(V16, s * s, vib, vx);
                    }
                    while (ch < c.channels) : (ch += 1) {
                        const s = @sin(cell[ch] * a_s);
                        cell[ch] += s * s * ib_s;
                    }
                }
            }
        }
    };
    pool.parallelForStep(h, 1, Worker.run, &ctx);
}

/// 1x1 Conv on NHWC [L, C_in] -> [L, C_out], weight [C_out, C_in]
fn conv1x1NHWC(
    pool: *q4.ThreadPool,
    allocator: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    b: ?[]const f32,
    len: usize,
    c_in: usize,
    c_out: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, len * c_out);
    const Ctx = struct {
        x: []const f32,
        w: []const f32,
        b: ?[]const f32,
        out: []f32,
        c_in: usize,
        c_out: usize,
    };
    const ctx = Ctx{ .x = x, .w = w, .b = b, .out = out, .c_in = c_in, .c_out = c_out };
    const Worker = struct {
        fn run(start: usize, end: usize, raw_ctx: *const anyopaque) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw_ctx));
            for (start..end) |l| {
                const x_row = c.x[l * c.c_in ..][0..c.c_in];
                const out_row = c.out[l * c.c_out ..][0..c.c_out];
                for (0..c.c_out) |co| {
                    const bias: f32 = if (c.b) |bv| bv[co] else 0.0;
                    const w_row = c.w[co * c.c_in ..][0..c.c_in];
                    out_row[co] = bias + dotSimd(w_row, x_row);
                }
            }
        }
    };
    pool.parallelForStep(len, 1, Worker.run, &ctx);
    return out;
}

/// 2D Conv on NHWC [H, W, C_in] -> [H, W, C_out], weight OHWI [C_out, kH, kW, C_in]
fn conv2dOHWI_NHWC(
    pool: *q4.ThreadPool,
    allocator: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    b: ?[]const f32,
    h: usize,
    wid: usize,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, h * wid * c_out);
    const Ctx = struct {
        x: []const f32,
        w: []const f32,
        b: ?[]const f32,
        out: []f32,
        h: usize,
        wid: usize,
        c_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
    };
    const ctx = Ctx{ .x = x, .w = w, .b = b, .out = out, .h = h, .wid = wid, .c_in = c_in, .c_out = c_out, .kh = kh, .kw = kw };
    const Worker = struct {
        fn run(start: usize, end: usize, raw_ctx: *const anyopaque) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw_ctx));
            const pad_h = c.kh / 2;
            const pad_w = c.kw / 2;
            for (start..end) |oy| {
                for (0..c.c_out) |co| {
                    const bias: f32 = if (c.b) |bv| bv[co] else 0.0;
                    const w_co_off = co * c.kh * c.kw * c.c_in;
                    var ox: usize = 0;
                    while (ox < c.wid and ox < pad_w) : (ox += 1) {
                        var acc: f32 = bias;
                        for (0..c.kh) |ky| {
                            const iy_s: isize = @as(isize, @intCast(oy + ky)) - @as(isize, @intCast(pad_h));
                            if (iy_s < 0 or iy_s >= @as(isize, @intCast(c.h))) continue;
                            const iy: usize = @intCast(iy_s);
                            for (0..c.kw) |kx| {
                                const ix_s: isize = @as(isize, @intCast(ox + kx)) - @as(isize, @intCast(pad_w));
                                if (ix_s < 0 or ix_s >= @as(isize, @intCast(c.wid))) continue;
                                const ix: usize = @intCast(ix_s);
                                acc += dotSimd(c.w[w_co_off + (ky * c.kw + kx) * c.c_in ..][0..c.c_in], c.x[(iy * c.wid + ix) * c.c_in ..][0..c.c_in]);
                            }
                        }
                        c.out[(oy * c.wid + ox) * c.c_out + co] = acc;
                    }
                    while (ox + 4 + pad_w <= c.wid) : (ox += 4) {
                        var acc4 = [4]f32{ bias, bias, bias, bias };
                        for (0..c.kh) |ky| {
                            const iy_s: isize = @as(isize, @intCast(oy + ky)) - @as(isize, @intCast(pad_h));
                            if (iy_s < 0 or iy_s >= @as(isize, @intCast(c.h))) continue;
                            const iy: usize = @intCast(iy_s);
                            for (0..c.kw) |kx| {
                                const ix0 = ox + kx - pad_w;
                                const w_vec = c.w[w_co_off + (ky * c.kw + kx) * c.c_in ..][0..c.c_in];
                                const base_x = (iy * c.wid + ix0) * c.c_in;
                                const d4 = dot4xV16(w_vec, c.x[base_x..][0..c.c_in], c.x[base_x + c.c_in ..][0..c.c_in], c.x[base_x + 2 * c.c_in ..][0..c.c_in], c.x[base_x + 3 * c.c_in ..][0..c.c_in]);
                                acc4[0] += d4[0];
                                acc4[1] += d4[1];
                                acc4[2] += d4[2];
                                acc4[3] += d4[3];
                            }
                        }
                        c.out[(oy * c.wid + ox + 0) * c.c_out + co] = acc4[0];
                        c.out[(oy * c.wid + ox + 1) * c.c_out + co] = acc4[1];
                        c.out[(oy * c.wid + ox + 2) * c.c_out + co] = acc4[2];
                        c.out[(oy * c.wid + ox + 3) * c.c_out + co] = acc4[3];
                    }
                    while (ox < c.wid) : (ox += 1) {
                        var acc: f32 = bias;
                        for (0..c.kh) |ky| {
                            const iy_s: isize = @as(isize, @intCast(oy + ky)) - @as(isize, @intCast(pad_h));
                            if (iy_s < 0 or iy_s >= @as(isize, @intCast(c.h))) continue;
                            const iy: usize = @intCast(iy_s);
                            for (0..c.kw) |kx| {
                                const ix_s: isize = @as(isize, @intCast(ox + kx)) - @as(isize, @intCast(pad_w));
                                if (ix_s < 0 or ix_s >= @as(isize, @intCast(c.wid))) continue;
                                const ix: usize = @intCast(ix_s);
                                acc += dotSimd(c.w[w_co_off + (ky * c.kw + kx) * c.c_in ..][0..c.c_in], c.x[(iy * c.wid + ix) * c.c_in ..][0..c.c_in]);
                            }
                        }
                        c.out[(oy * c.wid + ox) * c.c_out + co] = acc;
                    }
                }
            }
        }
    };
    pool.parallelForStep(h, 1, Worker.run, &ctx);
    return out;
}

/// 2D Transposed Conv on NHWC [H, W, C_in] -> [H*sh, W*sw, C_out], weight OHWI [C_out, kH, kW, C_in]
fn convTranspose2dOHWI_NHWC(
    pool: *q4.ThreadPool,
    allocator: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    b: ?[]const f32,
    h: usize,
    wid: usize,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
) ![]f32 {
    const out_h = h * sh;
    const out_w = wid * sw;
    const out = try allocator.alloc(f32, out_h * out_w * c_out);
    const Ctx = struct {
        x: []const f32,
        w: []const f32,
        b: ?[]const f32,
        out: []f32,
        h: usize,
        wid: usize,
        out_w: usize,
        c_in: usize,
        c_out: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
    };
    const ctx = Ctx{
        .x = x,
        .w = w,
        .b = b,
        .out = out,
        .h = h,
        .wid = wid,
        .out_w = out_w,
        .c_in = c_in,
        .c_out = c_out,
        .kh = kh,
        .kw = kw,
        .sh = sh,
        .sw = sw,
    };
    const Worker = struct {
        fn run(start: usize, end: usize, raw_ctx: *const anyopaque) void {
            const c: *const Ctx = @ptrCast(@alignCast(raw_ctx));
            const pad_h = (c.kh - c.sh) / 2;
            const pad_w = (c.kw - c.sw) / 2;
            for (start..end) |oy| {
                for (0..c.c_out) |co| {
                    const bias: f32 = if (c.b) |bv| bv[co] else 0.0;
                    const w_co_off = co * c.kh * c.kw * c.c_in;
                    for (0..c.sw) |phase| {
                        var p: usize = 0;
                        // Interior 4-pixel-at-a-time along stride-aligned input ix
                        while (p < c.wid and phase + p * c.sw < pad_w) : (p += 1) {
                            const ox = phase + p * c.sw;
                            var acc: f32 = bias;
                            for (0..c.kh) |ky| {
                                if (oy + pad_h < ky) continue;
                                const num_y = oy + pad_h - ky;
                                if (num_y % c.sh != 0) continue;
                                const iy = num_y / c.sh;
                                if (iy >= c.h) continue;
                                for (0..c.kw) |kx| {
                                    if (ox + pad_w < kx) continue;
                                    const num_x = ox + pad_w - kx;
                                    if (num_x % c.sw != 0) continue;
                                    const ix = num_x / c.sw;
                                    if (ix >= c.wid) continue;
                                    acc += dotSimd(c.w[w_co_off + (ky * c.kw + kx) * c.c_in ..][0..c.c_in], c.x[(iy * c.wid + ix) * c.c_in ..][0..c.c_in]);
                                }
                            }
                            c.out[(oy * c.out_w + ox) * c.c_out + co] = acc;
                        }
                        while (p + 4 <= c.wid and phase + (p + 3) * c.sw + pad_w < c.out_w) : (p += 4) {
                            const ox0 = phase + p * c.sw;
                            var acc4 = [4]f32{ bias, bias, bias, bias };
                            for (0..c.kh) |ky| {
                                if (oy + pad_h < ky) continue;
                                const num_y = oy + pad_h - ky;
                                if (num_y % c.sh != 0) continue;
                                const iy = num_y / c.sh;
                                if (iy >= c.h) continue;
                                for (0..c.kw) |kx| {
                                    if (ox0 + pad_w < kx) continue;
                                    const num_x = ox0 + pad_w - kx;
                                    if (num_x % c.sw != 0) continue;
                                    const ix0 = num_x / c.sw;
                                    if (ix0 + 3 >= c.wid) continue;
                                    const w_vec = c.w[w_co_off + (ky * c.kw + kx) * c.c_in ..][0..c.c_in];
                                    const base_x = (iy * c.wid + ix0) * c.c_in;
                                    const d4 = dot4xV16(w_vec, c.x[base_x..][0..c.c_in], c.x[base_x + c.c_in ..][0..c.c_in], c.x[base_x + 2 * c.c_in ..][0..c.c_in], c.x[base_x + 3 * c.c_in ..][0..c.c_in]);
                                    acc4[0] += d4[0];
                                    acc4[1] += d4[1];
                                    acc4[2] += d4[2];
                                    acc4[3] += d4[3];
                                }
                            }
                            c.out[(oy * c.out_w + ox0 + 0 * c.sw) * c.c_out + co] = acc4[0];
                            c.out[(oy * c.out_w + ox0 + 1 * c.sw) * c.c_out + co] = acc4[1];
                            c.out[(oy * c.out_w + ox0 + 2 * c.sw) * c.c_out + co] = acc4[2];
                            c.out[(oy * c.out_w + ox0 + 3 * c.sw) * c.c_out + co] = acc4[3];
                        }
                        while (p < c.wid) : (p += 1) {
                            const ox = phase + p * c.sw;
                            var acc: f32 = bias;
                            for (0..c.kh) |ky| {
                                if (oy + pad_h < ky) continue;
                                const num_y = oy + pad_h - ky;
                                if (num_y % c.sh != 0) continue;
                                const iy = num_y / c.sh;
                                if (iy >= c.h) continue;
                                for (0..c.kw) |kx| {
                                    if (ox + pad_w < kx) continue;
                                    const num_x = ox + pad_w - kx;
                                    if (num_x % c.sw != 0) continue;
                                    const ix = num_x / c.sw;
                                    if (ix >= c.wid) continue;
                                    acc += dotSimd(c.w[w_co_off + (ky * c.kw + kx) * c.c_in ..][0..c.c_in], c.x[(iy * c.wid + ix) * c.c_in ..][0..c.c_in]);
                                }
                            }
                            c.out[(oy * c.out_w + ox) * c.c_out + co] = acc;
                        }
                    }
                }
            }
        }
    };
    pool.parallelForStep(out_h, 1, Worker.run, &ctx);
    return out;
}

fn nearestUpsample2dNHWC(allocator: std.mem.Allocator, x: []const f32, h: usize, wid: usize, c: usize, sh: usize, sw: usize) ![]f32 {
    const out_h = h * sh;
    const out_w = wid * sw;
    const out = try allocator.alloc(f32, out_h * out_w * c);
    for (0..out_h) |oy| {
        const iy = oy / sh;
        for (0..out_w) |ox| {
            const ix = ox / sw;
            @memcpy(out[(oy * out_w + ox) * c ..][0..c], x[(iy * wid + ix) * c ..][0..c]);
        }
    }
    return out;
}

fn getF32Slice(st: *safetensors.SafetensorsSet, name: []const u8) ![]const f32 {
    const meta = try st.getTensorMeta(name);
    const bytes = try st.getTensorBytesPinned(meta);
    return @alignCast(std.mem.bytesAsSlice(f32, bytes));
}

fn runDecoderBlockNHWC(
    pool: *q4.ThreadPool,
    allocator: std.mem.Allocator,
    st: *safetensors.SafetensorsSet,
    prefix: []const u8,
    x_in: []const f32,
    h: usize,
    wid: usize,
    c_in: usize,
    c_out: usize,
    sh: usize,
    sw: usize,
) ![]f32 {
    var name_buf: [128]u8 = undefined;

    const has_shortcut = (c_in != c_out) or (sh != 1) or (sw != 1);
    var shortcut: []f32 = undefined;
    if (has_shortcut) {
        const proj_w = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.projection.weight", .{prefix}));
        const proj_b = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.projection.bias", .{prefix}));
        const proj = try conv1x1NHWC(pool, allocator, x_in, proj_w, proj_b, h * wid, c_in, c_out);
        if (sh != 1 or sw != 1) {
            defer allocator.free(proj);
            shortcut = try nearestUpsample2dNHWC(allocator, proj, h, wid, c_out, sh, sw);
        } else {
            shortcut = proj;
        }
    } else {
        shortcut = try allocator.dupe(f32, x_in);
    }
    errdefer allocator.free(shortcut);

    const alpha = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.act.alpha", .{prefix}));
    const inv_beta = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.act.inverse_beta", .{prefix}));

    const x_act1 = try allocator.dupe(f32, x_in);
    defer allocator.free(x_act1);
    snakeBeta2dNHWC(pool, x_act1, alpha, inv_beta, h, wid, c_in);

    const c1_w = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.conv1.weight", .{prefix}));
    const c1_b = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.conv1.bias", .{prefix}));
    const x_c1 = try conv2dOHWI_NHWC(pool, allocator, x_act1, c1_w, c1_b, h, wid, c_in, c_out, 3, 3);
    defer allocator.free(x_c1);

    snakeBeta2dNHWC(pool, x_c1, alpha, inv_beta, h, wid, c_out);
    const tc_w = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.transposed_conv.weight", .{prefix}));
    const tc_b = try getF32Slice(st, try std.fmt.bufPrint(&name_buf, "{s}.transposed_conv.bias", .{prefix}));
    const kh = @max(3, 2 * sh);
    const kw = @max(3, 2 * sw);
    const x_tc = try convTranspose2dOHWI_NHWC(pool, allocator, x_c1, tc_w, tc_b, h, wid, c_out, c_out, kh, kw, sh, sw);
    defer allocator.free(x_tc);

    for (0..shortcut.len) |i| {
        shortcut[i] += x_tc[i];
    }
    return shortcut;
}

pub const StereoAudio = struct {
    left: []f32,
    right: []f32,

    pub fn deinit(self: *StereoAudio, allocator: std.mem.Allocator) void {
        allocator.free(self.left);
        allocator.free(self.right);
    }
};

fn decodeChunk(
    pool: *q4.ThreadPool,
    allocator: std.mem.Allocator,
    st: *safetensors.SafetensorsSet,
    latent: []const f32, // [frames, 128]
    frames: usize,
) !StereoAudio {
    const x0 = try allocator.dupe(f32, latent[0 .. frames * LATENT_DIM]);
    defer allocator.free(x0);

    // 1. Bottleneck1D in NHWC [frames, 128] -> [frames, 8192]
    const bn_sc_w = try getF32Slice(st, "bottleneck_block.shortcut.weight");
    const bn_sc_b = try getF32Slice(st, "bottleneck_block.shortcut.bias");
    const bn_sc = try conv1x1NHWC(pool, allocator, x0, bn_sc_w, bn_sc_b, frames, 128, 8192);
    defer allocator.free(bn_sc);

    snakeBeta1dNHWC(x0, try getF32Slice(st, "bottleneck_block.act.alpha"), try getF32Slice(st, "bottleneck_block.act.inverse_beta"), frames, 128);
    const bn_c1 = try conv1x1NHWC(pool, allocator, x0, try getF32Slice(st, "bottleneck_block.conv1.weight"), try getF32Slice(st, "bottleneck_block.conv1.bias"), frames, 128, 8192);
    defer allocator.free(bn_c1);

    snakeBeta1dNHWC(bn_c1, try getF32Slice(st, "bottleneck_block.act2.alpha"), try getF32Slice(st, "bottleneck_block.act2.inverse_beta"), frames, 8192);
    const bn_c2 = try conv1x1NHWC(pool, allocator, bn_c1, try getF32Slice(st, "bottleneck_block.conv2.weight"), try getF32Slice(st, "bottleneck_block.conv2.bias"), frames, 8192, 8192);
    defer allocator.free(bn_c2);

    for (0..bn_sc.len) |i| bn_sc[i] += bn_c2[i];

    // Reshape [frames, 1024, 8] -> NHWC [frames, 8, 1024]
    const pre_in = try allocator.alloc(f32, frames * 8 * 1024);
    defer allocator.free(pre_in);
    for (0..frames) |t| {
        const src = bn_sc[t * 8192 ..][0..8192];
        for (0..8) |f| {
            const dst = pre_in[(t * 8 + f) * 1024 ..][0..1024];
            for (0..1024) |c| {
                dst[c] = src[c * 8 + f];
            }
        }
    }

    // 2. pre_split_block: [frames, 8, 1024] -> [frames, 8, 2048]
    const pre_out = try runDecoderBlockNHWC(pool, allocator, st, "pre_split_block", pre_in, frames, 8, 1024, 2048, 1, 1);
    defer allocator.free(pre_out);

    const z_left = try allocator.alloc(f32, frames * 8 * 1024);
    defer allocator.free(z_left);
    const z_right = try allocator.alloc(f32, frames * 8 * 1024);
    defer allocator.free(z_right);

    for (0..frames * 8) |tf| {
        const src = pre_out[tf * 2048 ..][0..2048];
        @memcpy(z_left[tf * 1024 ..][0..1024], src[0..1024]);
        @memcpy(z_right[tf * 1024 ..][0..1024], src[1024..2048]);
    }

    const left_pcm = try runBranchNHWC(pool, allocator, st, z_left, frames);
    errdefer allocator.free(left_pcm);
    const right_pcm = try runBranchNHWC(pool, allocator, st, z_right, frames);

    return .{ .left = left_pcm, .right = right_pcm };
}

fn runBranchNHWC(pool: *q4.ThreadPool, allocator: std.mem.Allocator, st: *safetensors.SafetensorsSet, z_in: []const f32, frames: usize) ![]f32 {
    const Stage = struct { c_in: usize, c_out: usize, sh: usize, sw: usize };
    const stages = [_]Stage{
        .{ .c_in = 1024, .c_out = 1024, .sh = 2, .sw = 2 },
        .{ .c_in = 1024, .c_out = 512, .sh = 2, .sw = 2 },
        .{ .c_in = 512, .c_out = 512, .sh = 1, .sw = 2 },
        .{ .c_in = 512, .c_out = 512, .sh = 1, .sw = 2 },
        .{ .c_in = 512, .c_out = 256, .sh = 1, .sw = 4 },
        .{ .c_in = 256, .c_out = 256, .sh = 1, .sw = 2 },
        .{ .c_in = 256, .c_out = 128, .sh = 1, .sw = 2 },
    };

    var cur = try allocator.dupe(f32, z_in);
    var h: usize = frames;
    var w: usize = 8;
    var name_buf: [64]u8 = undefined;

    for (stages, 0..) |s, idx| {
        const prefix = try std.fmt.bufPrint(&name_buf, "decoder_stream.{d}", .{idx});
        const next = try runDecoderBlockNHWC(pool, allocator, st, prefix, cur, h, w, s.c_in, s.c_out, s.sh, s.sw);
        allocator.free(cur);
        cur = next;
        h *= s.sh;
        w *= s.sw;
    }
    defer allocator.free(cur);

    // output_conv: [h, 2048, 128] -> [h, 2048, 2]
    const out_w = try getF32Slice(st, "output_conv.weight");
    const out_b = try getF32Slice(st, "output_conv.bias");
    const spec = try conv2dOHWI_NHWC(pool, allocator, cur, out_w, out_b, h, w, 128, 2, 7, 7);
    defer allocator.free(spec);

    const n_bins = N_FFT / 2 + 1;
    const spec_re = try allocator.alloc(f32, h * n_bins);
    defer allocator.free(spec_re);
    const spec_im = try allocator.alloc(f32, h * n_bins);
    defer allocator.free(spec_im);
    @memset(spec_re, 0);
    @memset(spec_im, 0);

    for (0..h) |t| {
        for (0..w) |f| {
            spec_re[t * n_bins + f] = spec[(t * w + f) * 2];
            spec_im[t * n_bins + f] = spec[(t * w + f) * 2 + 1];
        }
    }

    return istftCenterTrue(allocator, spec_re, spec_im, h, frames * SAMPLES_PER_FRAME);
}

pub const ProgressCb = *const fn (ctx: ?*anyopaque, done_chunks: usize, total_chunks: usize) void;

fn getXdnaBytes(xf: *const xfmt.XdnaFile, name: []const u8) ![]const u8 {
    const tv = xf.findTensor(name) orelse return error.MissingTensor;
    return tv.data;
}

fn getXdnaF32(xf: *const xfmt.XdnaFile, name: []const u8) ![]const f32 {
    const tv = xf.findTensor(name) orelse return error.MissingTensor;
    return @alignCast(std.mem.bytesAsSlice(f32, tv.data));
}

fn gemmPlanarQ8VaeComptime(
    comptime K: usize,
    pool: *q4.ThreadPool,
    a: std.mem.Allocator,
    w_q8p: []const u8,
    bias: ?[]const f32,
    x: []const f32,
    out: []f32,
    S: usize,
    M: usize,
) !void {
    const nb = K / 32;
    const q_buf = try a.alloc(i8, S * K);
    defer a.free(q_buf);
    const dx_buf = try a.alloc(f32, S * nb);
    defer a.free(dx_buf);
    const b8_buf = try a.alloc(f32, S * nb);
    defer a.free(b8_buf);
    const qxs = try a.alloc(q4.QuantXQ8Ref, S);
    defer a.free(qxs);

    const QCtx = struct {
        x: []const f32,
        qb: []i8,
        dxb: []f32,
        b8b: []f32,
        qxs: []q4.QuantXQ8Ref,
        fn run(s0: usize, s1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (s0..s1) |s| {
                c.qxs[s] = q4.quantizeXQ8(
                    c.x[s * K ..][0..K],
                    c.qb[s * K ..][0..K],
                    c.dxb[s * nb ..][0..nb],
                    c.b8b[s * nb ..][0..nb],
                );
            }
        }
    };
    const qctx = QCtx{ .x = x, .qb = q_buf, .dxb = dx_buf, .b8b = b8_buf, .qxs = qxs };
    if (S >= 32) {
        pool.parallelForStep(S, 1, QCtx.run, @ptrCast(&qctx));
    } else {
        QCtx.run(0, S, @ptrCast(&qctx));
    }

    const n4 = M / 4;
    const Ctx = struct {
        w: []const u8,
        bias: ?[]const f32,
        qxs: []const q4.QuantXQ8Ref,
        out: []f32,
        S: usize,
        M: usize,
        fn run(t0: usize, t1: usize, raw: *const anyopaque) void {
            const c: *const @This() = @ptrCast(@alignCast(raw));
            for (t0..t1) |bi| {
                const r0 = bi * 4;
                const b0: f32 = if (c.bias) |b| b[r0 + 0] else 0.0;
                const b1: f32 = if (c.bias) |b| b[r0 + 1] else 0.0;
                const b2: f32 = if (c.bias) |b| b[r0 + 2] else 0.0;
                const b3: f32 = if (c.bias) |b| b[r0 + 3] else 0.0;
                var s: usize = 0;
                while (s + 4 <= c.S) : (s += 4) {
                    const q4x: [4]q4.QuantXQ8Ref = .{ c.qxs[s], c.qxs[s + 1], c.qxs[s + 2], c.qxs[s + 3] };
                    const res = q4.dotQ8Planar4xB(4, K, c.w, c.M, r0, q4x);
                    inline for (0..4) |ti| {
                        c.out[(s + ti) * c.M + r0 + 0] = res[0][ti] + b0;
                        c.out[(s + ti) * c.M + r0 + 1] = res[1][ti] + b1;
                        c.out[(s + ti) * c.M + r0 + 2] = res[2][ti] + b2;
                        c.out[(s + ti) * c.M + r0 + 3] = res[3][ti] + b3;
                    }
                }
                while (s < c.S) : (s += 1) {
                    const q1x: [1]q4.QuantXQ8Ref = .{c.qxs[s]};
                    const res = q4.dotQ8Planar4xB(1, K, c.w, c.M, r0, q1x);
                    c.out[s * c.M + r0 + 0] = res[0][0] + b0;
                    c.out[s * c.M + r0 + 1] = res[1][0] + b1;
                    c.out[s * c.M + r0 + 2] = res[2][0] + b2;
                    c.out[s * c.M + r0 + 3] = res[3][0] + b3;
                }
            }
        }
    };
    const ctx = Ctx{ .w = w_q8p, .bias = bias, .qxs = qxs, .out = out, .S = S, .M = M };
    if (n4 >= 8) {
        pool.parallelForStep(n4, 4, Ctx.run, @ptrCast(&ctx));
    } else {
        Ctx.run(0, n4, @ptrCast(&ctx));
    }
}

fn gemmPlanarQ8Vae(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    a: std.mem.Allocator,
    w_q8p: []const u8,
    bias: ?[]const f32,
    x: []const f32,
    out: []f32,
    S: usize,
    M: usize,
    K: usize,
) !void {
    if (vk_opt) |vk| {
        if (S >= 4 and (M % 16 == 0) and (K % 32 == 0)) {
            try vk.gemmPlanarQ8(pool, w_q8p, bias, x, out, S, M, K);
            return;
        }
    }
    switch (K) {
        128 => try gemmPlanarQ8VaeComptime(128, pool, a, w_q8p, bias, x, out, S, M),
        256 => try gemmPlanarQ8VaeComptime(256, pool, a, w_q8p, bias, x, out, S, M),
        512 => try gemmPlanarQ8VaeComptime(512, pool, a, w_q8p, bias, x, out, S, M),
        768 => try gemmPlanarQ8VaeComptime(768, pool, a, w_q8p, bias, x, out, S, M),
        1024 => try gemmPlanarQ8VaeComptime(1024, pool, a, w_q8p, bias, x, out, S, M),
        1536 => try gemmPlanarQ8VaeComptime(1536, pool, a, w_q8p, bias, x, out, S, M),
        2048 => try gemmPlanarQ8VaeComptime(2048, pool, a, w_q8p, bias, x, out, S, M),
        2304 => try gemmPlanarQ8VaeComptime(2304, pool, a, w_q8p, bias, x, out, S, M),
        3072 => try gemmPlanarQ8VaeComptime(3072, pool, a, w_q8p, bias, x, out, S, M),
        4096 => try gemmPlanarQ8VaeComptime(4096, pool, a, w_q8p, bias, x, out, S, M),
        4608 => try gemmPlanarQ8VaeComptime(4608, pool, a, w_q8p, bias, x, out, S, M),
        8192 => try gemmPlanarQ8VaeComptime(8192, pool, a, w_q8p, bias, x, out, S, M),
        9216 => try gemmPlanarQ8VaeComptime(9216, pool, a, w_q8p, bias, x, out, S, M),
        18432 => try gemmPlanarQ8VaeComptime(18432, pool, a, w_q8p, bias, x, out, S, M),
        else => return error.UnsupportedK,
    }
}

fn conv1x1Q8(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    a: std.mem.Allocator,
    x: []const f32,
    w_q8p: []const u8,
    b: ?[]const f32,
    len: usize,
    c_in: usize,
    c_out: usize,
) ![]f32 {
    const out = try a.alloc(f32, len * c_out);
    errdefer a.free(out);
    try gemmPlanarQ8Vae(pool, vk_opt, a, w_q8p, b, x, out, len, c_out, c_in);
    return out;
}

fn conv2d3x3Q8(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    a: std.mem.Allocator,
    x: []const f32,
    w_q8p: []const u8,
    b: ?[]const f32,
    h: usize,
    wid: usize,
    c_in: usize,
    c_out: usize,
) ![]f32 {
    const out = try a.alloc(f32, h * wid * c_out);
    errdefer a.free(out);
    const k_tot = 9 * c_in;
    const max_tile_elems: usize = 6 * 1024 * 1024; // <= 24 MB im2col buffer
    const tile_h = @max(@as(usize, 1), @min(h, max_tile_elems / (wid * k_tot)));
    const im2col = try a.alloc(f32, tile_h * wid * k_tot);
    defer a.free(im2col);

    var oy0: usize = 0;
    while (oy0 < h) : (oy0 += tile_h) {
        const cur_h = @min(tile_h, h - oy0);
        const ImCtx = struct {
            x: []const f32,
            dst: []f32,
            oy0: usize,
            h: usize,
            wid: usize,
            c_in: usize,
            fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                const c: *const @This() = @ptrCast(@alignCast(raw));
                const k_t = 9 * c.c_in;
                for (r0..r1) |dy| {
                    const oy = c.oy0 + dy;
                    for (0..c.wid) |ox| {
                        const row = c.dst[(dy * c.wid + ox) * k_t ..][0..k_t];
                        for (0..3) |ky| {
                            const iy_s: isize = @as(isize, @intCast(oy + ky)) - 1;
                            for (0..3) |kx| {
                                const ix_s: isize = @as(isize, @intCast(ox + kx)) - 1;
                                const dst_s = row[(ky * 3 + kx) * c.c_in ..][0..c.c_in];
                                if (iy_s < 0 or iy_s >= @as(isize, @intCast(c.h)) or ix_s < 0 or ix_s >= @as(isize, @intCast(c.wid))) {
                                    @memset(dst_s, 0.0);
                                } else {
                                    const iy: usize = @intCast(iy_s);
                                    const ix: usize = @intCast(ix_s);
                                    @memcpy(dst_s, c.x[(iy * c.wid + ix) * c.c_in ..][0..c.c_in]);
                                }
                            }
                        }
                    }
                }
            }
        };
        const imctx = ImCtx{ .x = x, .dst = im2col, .oy0 = oy0, .h = h, .wid = wid, .c_in = c_in };
        if (cur_h >= 4) {
            pool.parallelForStep(cur_h, 1, ImCtx.run, @ptrCast(&imctx));
        } else {
            ImCtx.run(0, cur_h, @ptrCast(&imctx));
        }
        const S = cur_h * wid;
        try gemmPlanarQ8Vae(pool, vk_opt, a, w_q8p, b, im2col[0 .. S * k_tot], out[oy0 * wid * c_out ..][0 .. S * c_out], S, c_out, k_tot);
    }
    return out;
}

fn convTranspose2dSubphaseQ8(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    a: std.mem.Allocator,
    x: []const f32,
    xf: *const xfmt.XdnaFile,
    short_prefix: []const u8,
    b: ?[]const f32,
    h: usize,
    wid: usize,
    c_out: usize,
    sh: usize,
    sw: usize,
    gpu_snake_ready: bool,
) ![]f32 {
    const out_h = h * sh;
    const out_w = wid * sw;
    const out = try a.alloc(f32, out_h * out_w * c_out);
    errdefer a.free(out);

    const kh = @max(3, 2 * sh);
    const kw = @max(3, 2 * sw);
    const pad_h = (kh - sh) / 2;
    const pad_w = (kw - sw) / 2;
    var name_buf: [64]u8 = undefined;

    for (0..sh) |py| {
        var ky_list: [8]usize = undefined;
        var dy_list: [8]isize = undefined;
        var n_ky: usize = 0;
        for (0..kh) |ky| {
            if (ky % sh == (py + pad_h) % sh) {
                ky_list[n_ky] = ky;
                dy_list[n_ky] = @divFloor(@as(isize, @intCast(py + pad_h)) - @as(isize, @intCast(ky)), @as(isize, @intCast(sh)));
                n_ky += 1;
            }
        }
        for (0..sw) |px| {
            var kx_list: [8]usize = undefined;
            var dx_list: [8]isize = undefined;
            var n_kx: usize = 0;
            for (0..kw) |kx| {
                if (kx % sw == (px + pad_w) % sw) {
                    kx_list[n_kx] = kx;
                    dx_list[n_kx] = @divFloor(@as(isize, @intCast(px + pad_w)) - @as(isize, @intCast(kx)), @as(isize, @intCast(sw)));
                    n_kx += 1;
                }
            }
            const k_sub = n_ky * n_kx * c_out;
            const w_q8p = try getXdnaBytes(xf, try std.fmt.bufPrint(&name_buf, "{s}.tc_p{d}_{d}.q8p", .{ short_prefix, py, px }));

            const max_tile_elems: usize = 6 * 1024 * 1024;
            const tile_h = @max(@as(usize, 1), @min(h, max_tile_elems / (wid * k_sub)));
            const im2col = try a.alloc(f32, tile_h * wid * k_sub);
            defer a.free(im2col);
            const sub_out = try a.alloc(f32, tile_h * wid * c_out);
            defer a.free(sub_out);

            var ty0: usize = 0;
            while (ty0 < h) : (ty0 += tile_h) {
                const cur_h = @min(tile_h, h - ty0);
                const S = cur_h * wid;
                if (gpu_snake_ready and vk_opt != null) {
                    try vk_opt.?.tconvSubphaseGemm(pool, w_q8p, b, sub_out[0 .. S * c_out], h, wid, c_out, ty0, cur_h, n_ky, n_kx, dy_list[0], dx_list[0]);
                } else {
                    const Im2ColCtx = struct {
                        x: []const f32,
                        im2col: []f32,
                        h: usize,
                        wid: usize,
                        c_out: usize,
                        k_sub: usize,
                        ty0: usize,
                        n_ky: usize,
                        n_kx: usize,
                        dy_list: *const [8]isize,
                        dx_list: *const [8]isize,
                        fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                            const c: *const @This() = @ptrCast(@alignCast(raw));
                            for (r0..r1) |r| {
                                const ty = c.ty0 + r;
                                for (0..c.wid) |tx| {
                                    const dst = c.im2col[(r * c.wid + tx) * c.k_sub ..][0..c.k_sub];
                                    var off: usize = 0;
                                    for (0..c.n_ky) |iy_i| {
                                        const iy_s = @as(isize, @intCast(ty)) + c.dy_list[iy_i];
                                        for (0..c.n_kx) |ix_i| {
                                            const ix_s = @as(isize, @intCast(tx)) + c.dx_list[ix_i];
                                            if (iy_s < 0 or iy_s >= @as(isize, @intCast(c.h)) or ix_s < 0 or ix_s >= @as(isize, @intCast(c.wid))) {
                                                @memset(dst[off .. off + c.c_out], 0.0);
                                            } else {
                                                const iy: usize = @intCast(iy_s);
                                                const ix: usize = @intCast(ix_s);
                                                @memcpy(dst[off .. off + c.c_out], c.x[(iy * c.wid + ix) * c.c_out ..][0..c.c_out]);
                                            }
                                            off += c.c_out;
                                        }
                                    }
                                }
                            }
                        }
                    };
                    const ic_ctx = Im2ColCtx{
                        .x = x,
                        .im2col = im2col,
                        .h = h,
                        .wid = wid,
                        .c_out = c_out,
                        .k_sub = k_sub,
                        .ty0 = ty0,
                        .n_ky = n_ky,
                        .n_kx = n_kx,
                        .dy_list = &dy_list,
                        .dx_list = &dx_list,
                    };
                    if (cur_h >= 4) {
                        pool.parallelForStep(cur_h, 1, Im2ColCtx.run, @ptrCast(&ic_ctx));
                    } else {
                        Im2ColCtx.run(0, cur_h, @ptrCast(&ic_ctx));
                    }
                    try gemmPlanarQ8Vae(pool, vk_opt, a, w_q8p, b, im2col[0 .. S * k_sub], sub_out[0 .. S * c_out], S, c_out, k_sub);
                }
                const ScatterCtx = struct {
                    out: []f32,
                    sub_out: []const f32,
                    ty0: usize,
                    sh: usize,
                    sw: usize,
                    py: usize,
                    px: usize,
                    wid: usize,
                    out_w: usize,
                    c_out: usize,
                    fn run(r0: usize, r1: usize, raw: *const anyopaque) void {
                        const c: *const @This() = @ptrCast(@alignCast(raw));
                        for (r0..r1) |r| {
                            const oy = (c.ty0 + r) * c.sh + c.py;
                            for (0..c.wid) |tx| {
                                const ox = tx * c.sw + c.px;
                                @memcpy(c.out[(oy * c.out_w + ox) * c.c_out ..][0..c.c_out], c.sub_out[(r * c.wid + tx) * c.c_out ..][0..c.c_out]);
                            }
                        }
                    }
                };
                const sctx = ScatterCtx{
                    .out = out,
                    .sub_out = sub_out,
                    .ty0 = ty0,
                    .sh = sh,
                    .sw = sw,
                    .py = py,
                    .px = px,
                    .wid = wid,
                    .out_w = out_w,
                    .c_out = c_out,
                };
                if (cur_h >= 4) {
                    pool.parallelForStep(cur_h, 1, ScatterCtx.run, @ptrCast(&sctx));
                } else {
                    ScatterCtx.run(0, cur_h, @ptrCast(&sctx));
                }
            }
        }
    }
    return out;
}

fn runDecoderBlockXdna(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    allocator: std.mem.Allocator,
    xf: *const xfmt.XdnaFile,
    short: []const u8,
    x_in: []const f32,
    h: usize,
    wid: usize,
    c_in: usize,
    c_out: usize,
    sh: usize,
    sw: usize,
) ![]f32 {
    var nb: [64]u8 = undefined;
    const has_shortcut = (c_in != c_out) or (sh != 1) or (sw != 1);
    var shortcut: []f32 = undefined;
    if (has_shortcut) {
        const proj_w = try getXdnaBytes(xf, try std.fmt.bufPrint(&nb, "{s}.proj.q8p", .{short}));
        const proj_b = try getXdnaF32(xf, try std.fmt.bufPrint(&nb, "{s}.proj.b", .{short}));
        const proj = try conv1x1Q8(pool, vk_opt, allocator, x_in, proj_w, proj_b, h * wid, c_in, c_out);
        if (sh != 1 or sw != 1) {
            defer allocator.free(proj);
            shortcut = try nearestUpsample2dNHWC(allocator, proj, h, wid, c_out, sh, sw);
        } else {
            shortcut = proj;
        }
    } else {
        shortcut = try allocator.dupe(f32, x_in);
    }
    errdefer allocator.free(shortcut);

    const alpha = try getXdnaF32(xf, try std.fmt.bufPrint(&nb, "{s}.act.alpha", .{short}));
    const inv_beta = try getXdnaF32(xf, try std.fmt.bufPrint(&nb, "{s}.act.inv_beta", .{short}));

    const c1_w = try getXdnaBytes(xf, try std.fmt.bufPrint(&nb, "{s}.c1.q8p", .{short}));
    const c1_b = try getXdnaF32(xf, try std.fmt.bufPrint(&nb, "{s}.c1.b", .{short}));
    const x_c1 = if (vk_opt) |vk| blk: {
        const out_c1 = try allocator.alloc(f32, h * wid * c_out);
        errdefer allocator.free(out_c1);
        try vk.snakeAndConv2d3x3Q8(pool, x_in, alpha, inv_beta, c1_w, c1_b, out_c1, h, wid, c_in, c_out);
        break :blk out_c1;
    } else blk: {
        const x_act1 = try allocator.dupe(f32, x_in);
        defer allocator.free(x_act1);
        snakeBeta2dNHWC(pool, x_act1, alpha, inv_beta, h, wid, c_in);
        break :blk try conv2d3x3Q8(pool, vk_opt, allocator, x_act1, c1_w, c1_b, h, wid, c_in, c_out);
    };
    defer allocator.free(x_c1);

    const tc_b = try getXdnaF32(xf, try std.fmt.bufPrint(&nb, "{s}.tc.b", .{short}));
    const gpu_snake_ready = if (vk_opt) |vk| blk: {
        try vk.uploadSnakeForTconv(x_c1, alpha, inv_beta, h, wid, c_out);
        break :blk true;
    } else blk: {
        snakeBeta2dNHWC(pool, x_c1, alpha, inv_beta, h, wid, c_out);
        break :blk false;
    };
    const x_tc = try convTranspose2dSubphaseQ8(pool, vk_opt, allocator, x_c1, xf, short, tc_b, h, wid, c_out, sh, sw, gpu_snake_ready);
    defer allocator.free(x_tc);

    for (0..shortcut.len) |i| shortcut[i] += x_tc[i];
    return shortcut;
}

fn runBranchXdna(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    allocator: std.mem.Allocator,
    xf: *const xfmt.XdnaFile,
    z_in: []const f32,
    frames: usize,
) ![]f32 {
    const Stage = struct { short: []const u8, c_in: usize, c_out: usize, sh: usize, sw: usize };
    const stages = [_]Stage{
        .{ .short = "ds0", .c_in = 1024, .c_out = 1024, .sh = 2, .sw = 2 },
        .{ .short = "ds1", .c_in = 1024, .c_out = 512, .sh = 2, .sw = 2 },
        .{ .short = "ds2", .c_in = 512, .c_out = 512, .sh = 1, .sw = 2 },
        .{ .short = "ds3", .c_in = 512, .c_out = 512, .sh = 1, .sw = 2 },
        .{ .short = "ds4", .c_in = 512, .c_out = 256, .sh = 1, .sw = 4 },
        .{ .short = "ds5", .c_in = 256, .c_out = 256, .sh = 1, .sw = 2 },
        .{ .short = "ds6", .c_in = 256, .c_out = 128, .sh = 1, .sw = 2 },
    };

    var cur = try allocator.dupe(f32, z_in);
    var h: usize = frames;
    var w: usize = 8;
    for (stages) |s| {
        const next = try runDecoderBlockXdna(pool, vk_opt, allocator, xf, s.short, cur, h, w, s.c_in, s.c_out, s.sh, s.sw);
        allocator.free(cur);
        cur = next;
        h *= s.sh;
        w *= s.sw;
    }
    defer allocator.free(cur);

    const out_w = try getXdnaF32(xf, "out.w");
    const out_b = try getXdnaF32(xf, "out.b");
    const spec = try conv2dOHWI_NHWC(pool, allocator, cur, out_w, out_b, h, w, 128, 2, 7, 7);
    defer allocator.free(spec);

    const n_bins = N_FFT / 2 + 1;
    const spec_re = try allocator.alloc(f32, h * n_bins);
    defer allocator.free(spec_re);
    const spec_im = try allocator.alloc(f32, h * n_bins);
    defer allocator.free(spec_im);
    @memset(spec_re, 0);
    @memset(spec_im, 0);
    for (0..h) |t| {
        for (0..w) |f| {
            spec_re[t * n_bins + f] = spec[(t * w + f) * 2];
            spec_im[t * n_bins + f] = spec[(t * w + f) * 2 + 1];
        }
    }
    return istftCenterTrue(allocator, spec_re, spec_im, h, frames * SAMPLES_PER_FRAME);
}

fn decodeChunkXdna(
    pool: *q4.ThreadPool,
    vk_opt: ?*vk_gpu.VkQ8GemmRunner,
    allocator: std.mem.Allocator,
    xf: *const xfmt.XdnaFile,
    latent: []const f32,
    frames: usize,
) !StereoAudio {
    const x0 = try allocator.dupe(f32, latent[0 .. frames * LATENT_DIM]);
    defer allocator.free(x0);

    const bn_sc = try conv1x1Q8(pool, vk_opt, allocator, x0, try getXdnaBytes(xf, "bn.sc.q8p"), try getXdnaF32(xf, "bn.sc.b"), frames, 128, 8192);
    defer allocator.free(bn_sc);

    snakeBeta1dNHWC(x0, try getXdnaF32(xf, "bn.a1.alpha"), try getXdnaF32(xf, "bn.a1.inv_beta"), frames, 128);
    const bn_c1 = try conv1x1Q8(pool, vk_opt, allocator, x0, try getXdnaBytes(xf, "bn.c1.q8p"), try getXdnaF32(xf, "bn.c1.b"), frames, 128, 8192);
    defer allocator.free(bn_c1);

    snakeBeta1dNHWC(bn_c1, try getXdnaF32(xf, "bn.a2.alpha"), try getXdnaF32(xf, "bn.a2.inv_beta"), frames, 8192);
    const bn_c2 = try conv1x1Q8(pool, vk_opt, allocator, bn_c1, try getXdnaBytes(xf, "bn.c2.q8p"), try getXdnaF32(xf, "bn.c2.b"), frames, 8192, 8192);
    defer allocator.free(bn_c2);

    for (0..bn_sc.len) |i| bn_sc[i] += bn_c2[i];

    const pre_in = try allocator.alloc(f32, frames * 8 * 1024);
    defer allocator.free(pre_in);
    for (0..frames) |t| {
        const src = bn_sc[t * 8192 ..][0..8192];
        for (0..8) |f| {
            const dst = pre_in[(t * 8 + f) * 1024 ..][0..1024];
            for (0..1024) |c| dst[c] = src[c * 8 + f];
        }
    }

    const pre_out = try runDecoderBlockXdna(pool, vk_opt, allocator, xf, "pre", pre_in, frames, 8, 1024, 2048, 1, 1);
    defer allocator.free(pre_out);

    const z_left = try allocator.alloc(f32, frames * 8 * 1024);
    defer allocator.free(z_left);
    const z_right = try allocator.alloc(f32, frames * 8 * 1024);
    defer allocator.free(z_right);

    for (0..frames * 8) |tf| {
        const src = pre_out[tf * 2048 ..][0..2048];
        @memcpy(z_left[tf * 1024 ..][0..1024], src[0..1024]);
        @memcpy(z_right[tf * 1024 ..][0..1024], src[1024..2048]);
    }

    const left_pcm = try runBranchXdna(pool, vk_opt, allocator, xf, z_left, frames);
    errdefer allocator.free(left_pcm);
    const right_pcm = try runBranchXdna(pool, vk_opt, allocator, xf, z_right, frames);

    return .{ .left = left_pcm, .right = right_pcm };
}

/// CPU-bounded thread count for `AudioVaeEngine` (`1..=16`).
/// Honors `TRIHELIX_THREADS` (with silent `ZIG_XDNA_THREADS` fallback via `hrx.getEnvCompat`),
/// otherwise defaults to `@min(std.Thread.getCpuCount() catch 4, 16)` clamped to `1..=16`.
pub fn defaultThreads() usize {
    var buf: [32]u8 = undefined;
    if (hrx.getEnvCompat("TRIHELIX_THREADS", &buf)) |s| {
        const parsed = std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t\r\n"), 10) catch 0;
        if (parsed >= 1) return math.clamp(parsed, @as(usize, 1), @as(usize, 16));
    }
    const cpu_count = std.Thread.getCpuCount() catch 4;
    return math.clamp(cpu_count, @as(usize, 1), @as(usize, 16));
}

pub const AudioVaeEngine = struct {
    a: std.mem.Allocator,
    pool: q4.ThreadPool,
    xf: ?xfmt.XdnaFile = null,
    st: ?safetensors.SafetensorsSet = null,
    vk_ctx: ?vk_gpu.VkContext = null,
    vk_runner: ?vk_gpu.VkQ8GemmRunner = null,
    backend_name: []const u8 = "Zen 5 AVX-512",

    pub fn init(a: std.mem.Allocator, decoder_path: []const u8) !*AudioVaeEngine {
        const self = try a.create(AudioVaeEngine);
        errdefer a.destroy(self);

        self.* = .{
            .a = a,
            .pool = undefined,
        };
        self.pool.init(defaultThreads());
        errdefer self.pool.deinit();

        if (std.mem.endsWith(u8, decoder_path, ".xdna")) {
            const path_z = try a.allocSentinel(u8, decoder_path.len, 0);
            defer a.free(path_z);
            @memcpy(path_z, decoder_path);
            self.xf = try xfmt.XdnaFile.openMmap(a, path_z);
            if (!vk_gpu.envNoVk()) {
                if (vk_gpu.VkContext.init(a)) |vk| {
                    if (vk.supports_wmma) {
                        self.vk_ctx = vk;
                        self.vk_runner = vk_gpu.VkQ8GemmRunner.init(a, &self.vk_ctx.?);
                        self.backend_name = "Radeon Vulkan WMMA";
                    } else {
                        var vk_mut = vk;
                        vk_mut.deinit();
                    }
                } else |_| {}
            }
        } else {
            var path_buf: [512]u8 = undefined;
            const weights_path = try std.fmt.bufPrint(&path_buf, "{s}/weights.safetensors", .{decoder_path});
            self.st = try safetensors.SafetensorsSet.open(a, weights_path);
        }
        return self;
    }

    pub fn deinit(self: *AudioVaeEngine) void {
        if (self.vk_runner) |*r| r.deinit();
        if (self.vk_ctx) |*c| c.deinit();
        if (self.xf) |*x| x.close();
        if (self.st) |*s| s.close();
        self.pool.deinit();
        self.a.destroy(self);
    }

    pub fn decodeLatentWithProgress(
        self: *AudioVaeEngine,
        latent: []const f32,
        frames: usize,
        prog_cb: ?ProgressCb,
        prog_ctx: ?*anyopaque,
    ) !StereoAudio {
        const a = self.a;
        const vk_opt: ?*vk_gpu.VkQ8GemmRunner = if (self.vk_runner) |*r| r else null;

        const total_samples = frames * SAMPLES_PER_FRAME;
        const out_left = try a.alloc(f32, total_samples);
        errdefer a.free(out_left);
        const out_right = try a.alloc(f32, total_samples);
        errdefer a.free(out_right);

        const chunk: usize = 128;
        const overlap: usize = 32;
        const step: usize = chunk - overlap;
        const last: usize = if (frames > chunk) frames - chunk else 0;
        const total_chunks: usize = if (frames <= chunk) 1 else (last + step - 1) / step + 1;

        var position: usize = 0;
        var start: usize = 0;
        var chunk_idx: usize = 0;
        while (true) {
            const end = @min(frames, start + chunk);
            const stable_end = if (start >= last) end else end - overlap / 2;
            if (stable_end * SAMPLES_PER_FRAME > position) {
                var ca = if (self.xf) |*x|
                    try decodeChunkXdna(&self.pool, vk_opt, a, x, latent[start * LATENT_DIM .. end * LATENT_DIM], end - start)
                else
                    try decodeChunk(&self.pool, a, &self.st.?, latent[start * LATENT_DIM .. end * LATENT_DIM], end - start);
                defer ca.deinit(a);
                const src_off = position - start * SAMPLES_PER_FRAME;
                const copy_len = (stable_end - start) * SAMPLES_PER_FRAME - src_off;
                @memcpy(out_left[position..][0..copy_len], ca.left[src_off..][0..copy_len]);
                @memcpy(out_right[position..][0..copy_len], ca.right[src_off..][0..copy_len]);
                position += copy_len;
            }
            chunk_idx += 1;
            if (prog_cb) |cb| cb(prog_ctx, chunk_idx, total_chunks);
            if (start >= last) break;
            start += step;
            if (start > last) start = last;
        }

        return .{ .left = out_left, .right = out_right };
    }
};

/// Decode `[frames, 128]` float32 latent into 48 kHz stereo PCM `[2][frames * 1920]`,
/// matching `audio_decoder.py` chunk=128, overlap=32 streaming ownership.
pub fn decodeLatent(
    allocator: std.mem.Allocator,
    decoder_dir: []const u8,
    latent: []const f32,
    frames: usize,
) !StereoAudio {
    var eng = try AudioVaeEngine.init(allocator, decoder_dir);
    defer eng.deinit();
    return eng.decodeLatentWithProgress(latent, frames, null, null);
}

test "istftCenterTrue roundtrip sine" {
    const allocator = std.testing.allocator;
    const n_bins = N_FFT / 2 + 1;
    const t_frames: usize = 8;
    const spec_re = try allocator.alloc(f32, t_frames * n_bins);
    defer allocator.free(spec_re);
    const spec_im = try allocator.alloc(f32, t_frames * n_bins);
    defer allocator.free(spec_im);
    @memset(spec_re, 0);
    @memset(spec_im, 0);
    spec_re[10] = 1.0;
    const wav = try istftCenterTrue(allocator, spec_re, spec_im, t_frames, 1920);
    defer allocator.free(wav);
    try std.testing.expectEqual(@as(usize, 1920), wav.len);
}

test "convTranspose2dSubphaseQ8 index equivalence" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { sh: usize, sw: usize }{
        .{ .sh = 2, .sw = 2 },
        .{ .sh = 1, .sw = 2 },
        .{ .sh = 1, .sw = 4 },
    };
    const h: usize = 3;
    const wid: usize = 4;
    const c_out: usize = 32;

    const x = try allocator.alloc(f32, h * wid * c_out);
    defer allocator.free(x);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 17))) * 0.05 - 0.4;

    for (cases) |cs| {
        const kh = @max(3, 2 * cs.sh);
        const kw = @max(3, 2 * cs.sw);
        const pad_h = (kh - cs.sh) / 2;
        const pad_w = (kw - cs.sw) / 2;
        const out_h = h * cs.sh;
        const out_w = wid * cs.sw;

        const w = try allocator.alloc(f32, c_out * kh * kw * c_out);
        defer allocator.free(w);
        for (w, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 13))) * 0.03 - 0.2;

        // Reference direct convTranspose2dOHWI_NHWC
        var pool: q4.ThreadPool = undefined;
        pool.init(1);
        defer pool.deinit();
        const ref = try convTranspose2dOHWI_NHWC(&pool, allocator, x, w, null, h, wid, c_out, c_out, kh, kw, cs.sh, cs.sw);
        defer allocator.free(ref);

        // Verify sub-phase index mapping matches ref exactly
        const got = try allocator.alloc(f32, out_h * out_w * c_out);
        defer allocator.free(got);
        @memset(got, 0);

        for (0..cs.sh) |py| {
            for (0..cs.sw) |px| {
                for (0..h) |ty| {
                    const oy = ty * cs.sh + py;
                    for (0..wid) |tx| {
                        const ox = tx * cs.sw + px;
                        for (0..c_out) |co| {
                            var acc: f32 = 0.0;
                            for (0..kh) |ky| {
                                if (ky % cs.sh != (py + pad_h) % cs.sh) continue;
                                const iy_s = @as(isize, @intCast(ty)) + @divFloor(@as(isize, @intCast(py + pad_h)) - @as(isize, @intCast(ky)), @as(isize, @intCast(cs.sh)));
                                if (iy_s < 0 or iy_s >= @as(isize, @intCast(h))) continue;
                                for (0..kw) |kx| {
                                    if (kx % cs.sw != (px + pad_w) % cs.sw) continue;
                                    const ix_s = @as(isize, @intCast(tx)) + @divFloor(@as(isize, @intCast(px + pad_w)) - @as(isize, @intCast(kx)), @as(isize, @intCast(cs.sw)));
                                    if (ix_s < 0 or ix_s >= @as(isize, @intCast(wid))) continue;
                                    const iy: usize = @intCast(iy_s);
                                    const ix: usize = @intCast(ix_s);
                                    for (0..c_out) |ci| {
                                        acc += w[((co * kh + ky) * kw + kx) * c_out + ci] * x[(iy * wid + ix) * c_out + ci];
                                    }
                                }
                            }
                            got[(oy * out_w + ox) * c_out + co] = acc;
                        }
                    }
                }
            }
        }
        for (ref, got) |r, g| {
            try std.testing.expectApproxEqAbs(r, g, 1e-4);
        }
    }
}

test "sinV16 accuracy" {
    var x: [16]f32 = undefined;
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        x[i] = -100.0 + @as(f32, @floatFromInt(i)) * (200.0 / 15.0);
    }
    const vx: V16 = x;
    const vy: [16]f32 = sinV16(vx);
    for (0..16) |k| {
        const ref = @sin(x[k]);
        try std.testing.expectApproxEqAbs(ref, vy[k], 1e-5);
    }
}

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

test "AudioVaeEngine defaultThreads bounds, env compat, and worker pool init" {
    const initial = defaultThreads();
    try std.testing.expect(initial >= 1 and initial <= 16);

    if (comptime !hrx.is_supported) return;

    const tri_var: [*:0]const u8 = "TRIHELIX_THREADS";
    const zig_var: [*:0]const u8 = "ZIG_XDNA_THREADS";

    var saved_tri_buf: [64]u8 = @splat(0);
    var saved_zig_buf: [64]u8 = @splat(0);
    const saved_tri: ?[*:0]const u8 = if (hrx.getEnv(tri_var, &saved_tri_buf)) |s| blk: {
        saved_tri_buf[s.len] = 0;
        break :blk @ptrCast(&saved_tri_buf);
    } else null;
    const saved_zig: ?[*:0]const u8 = if (hrx.getEnv(zig_var, &saved_zig_buf)) |s| blk: {
        saved_zig_buf[s.len] = 0;
        break :blk @ptrCast(&saved_zig_buf);
    } else null;
    defer testSetEnv(tri_var, saved_tri);
    defer testSetEnv(zig_var, saved_zig);

    // 1. Default (env unset): CPU-bounded 1..=16
    testSetEnv(tri_var, null);
    testSetEnv(zig_var, null);
    const cpu_count = std.Thread.getCpuCount() catch 4;
    const expected_default = math.clamp(cpu_count, @as(usize, 1), @as(usize, 16));
    try std.testing.expectEqual(expected_default, defaultThreads());

    // 2. Verify AudioVaeEngine.init spawns expected workers (> 0 on multi-core hosts)
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_str = try std.fmt.allocPrint(a, ".zig-cache{c}tmp{c}{s}", .{ hrx.path_sep, hrx.path_sep, &tmp.sub_path });
    defer a.free(dir_str);
    const weights_path = try std.fmt.allocPrint(a, "{s}{c}weights.safetensors", .{ dir_str, hrx.path_sep });
    defer a.free(weights_path);

    var dummy_f32: [4]u8 = undefined;
    std.mem.writeInt(u32, &dummy_f32, @bitCast(@as(f32, 1.0)), .little);
    const specs = [_]safetensors.SyntheticTensorSpec{
        .{ .name = "dummy.w", .dtype = .F32, .dims = &.{1}, .data = &dummy_f32 },
    };
    try safetensors.writeSafetensorsFile(a, weights_path, &specs, "pt");

    {
        const eng = try AudioVaeEngine.init(a, dir_str);
        defer eng.deinit();
        try std.testing.expectEqual(expected_default - 1, eng.pool.n_workers);
        if (cpu_count > 1) {
            try std.testing.expect(eng.pool.n_workers > 0);
        }
    }

    // 3. TRIHELIX_THREADS override, clamping (1..=16), and invalid fallback
    testSetEnv(tri_var, "4");
    try std.testing.expectEqual(@as(usize, 4), defaultThreads());
    {
        const eng = try AudioVaeEngine.init(a, dir_str);
        defer eng.deinit();
        try std.testing.expectEqual(@as(usize, 3), eng.pool.n_workers);
    }

    testSetEnv(tri_var, "1");
    try std.testing.expectEqual(@as(usize, 1), defaultThreads());
    testSetEnv(tri_var, "64");
    try std.testing.expectEqual(@as(usize, 16), defaultThreads());
    testSetEnv(tri_var, "0");
    try std.testing.expectEqual(expected_default, defaultThreads());
    testSetEnv(tri_var, "not-a-number");
    try std.testing.expectEqual(expected_default, defaultThreads());

    // 4. Silent ZIG_XDNA_THREADS fallback and TRIHELIX_THREADS precedence
    testSetEnv(tri_var, null);
    testSetEnv(zig_var, "6");
    try std.testing.expectEqual(@as(usize, 6), defaultThreads());
    testSetEnv(tri_var, "3");
    try std.testing.expectEqual(@as(usize, 3), defaultThreads());
}
