//! `music_studio` — Reusable pure-Zig ACE-Music-V1-Flash pipeline (`trihelix music`)
//! + embedded zero-dependency Web Studio (`trihelix serve-music`).

const std = @import("std");
const hrx = @import("hrx.zig");
const alm = @import("ace_lm_npu.zig");
const adsp = @import("ace_dspark_npu.zig");
const adit = @import("ace_dit.zig");
const avae = @import("audio_vae.zig");
const win = hrx.win;

const STUDIO_HTML = @embedFile("music_studio.html");

pub const TakeRecord = struct {
    id: u64 = 0,
    caption: [128]u8 = @splat(0),
    caption_len: usize = 0,
    bpm: [16]u8 = @splat(0),
    bpm_len: usize = 0,
    key: [24]u8 = @splat(0),
    key_len: usize = 0,
    duration: usize = 0,
    tokens: usize = 0,
    elapsed_s: f64 = 0.0,
    wav_path: [256]u8 = @splat(0),
    wav_len: usize = 0,
};

pub const MusicJobState = struct {
    mu: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    busy: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    status: []const u8 = "idle",
    stage_pct: usize = 0,
    stage_detail: [128]u8 = @splat(0),
    stage_detail_len: usize = 0,
    backend_lm: []const u8 = "Zen 5 AVX-512",
    backend_dit: []const u8 = "Zen 5 AVX-512",
    backend_vae: []const u8 = "Zen 5 AVX-512",
    load_ms: u64 = 0,
    music_tokens: usize = 0,
    unique_tokens: usize = 0,
    tok_per_s: f64 = 0.0,
    elapsed_s: f64 = 0.0,
    generation_id: u64 = 0,
    plan_text: [2048]u8 = undefined,
    plan_len: usize = 0,
    last_wav_path: [512]u8 = undefined,
    last_wav_len: usize = 0,
    takes: [64]TakeRecord = @splat(.{}),
    n_takes: usize = 0,

    pub fn lock(self: *MusicJobState) void {
        while (self.mu.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
    }

    pub fn unlock(self: *MusicJobState) void {
        self.mu.store(0, .release);
    }

    pub fn setStatus(self: *MusicJobState, st: []const u8) void {
        self.lock();
        defer self.unlock();
        self.status = st;
    }

    pub fn setProgress(self: *MusicJobState, st: []const u8, pct: usize, detail: []const u8) void {
        self.lock();
        defer self.unlock();
        self.status = st;
        self.stage_pct = pct;
        const n = @min(detail.len, self.stage_detail.len);
        @memcpy(self.stage_detail[0..n], detail[0..n]);
        self.stage_detail_len = n;
    }

    pub fn setPlan(self: *MusicJobState, plan: []const u8) void {
        self.lock();
        defer self.unlock();
        const n = @min(plan.len, self.plan_text.len);
        @memcpy(self.plan_text[0..n], plan[0..n]);
        self.plan_len = n;
    }
};

pub const StudioEngines = struct {
    lm: *alm.AceMusicLmEngine,
    dspark: ?*adsp.AceDsparkDrafter,
    dit: *adit.AceDitEngine,
    vae: *avae.AudioVaeEngine,

    pub fn init(
        a: std.mem.Allocator,
        univ_dir: [*:0]const u8,
        lm_xdna: [*:0]const u8,
        dspark_xdna_opt: ?[*:0]const u8,
        dit_xdna: []const u8,
        decoder_dir: []const u8,
    ) !StudioEngines {
        const lm = try alm.AceMusicLmEngine.init(a, univ_dir, lm_xdna, 4096);
        errdefer lm.deinit();
        var dspark: ?*adsp.AceDsparkDrafter = null;
        if (dspark_xdna_opt) |dp| {
            const dp_s = std.mem.span(dp);
            if (!std.mem.eql(u8, dp_s, "none")) {
                dspark = try adsp.AceDsparkDrafter.init(a, dp, 4096);
            }
        }
        errdefer if (dspark) |d| d.deinit();
        const dit = try adit.AceDitEngine.init(a, dit_xdna);
        errdefer dit.deinit();
        const vae = try avae.AudioVaeEngine.init(a, decoder_dir);
        return .{ .lm = lm, .dspark = dspark, .dit = dit, .vae = vae };
    }

    pub fn deinit(self: *StudioEngines) void {
        self.vae.deinit();
        self.dit.deinit();
        if (self.dspark) |d| d.deinit();
        self.lm.deinit();
    }
};

fn nowUs(freq: i64) f64 {
    if (comptime hrx.is_supported) {
        var t: i64 = 0;
        _ = win.QueryPerformanceCounter(&t);
        if (freq > 0) return @as(f64, @floatFromInt(t)) * 1_000_000.0 / @as(f64, @floatFromInt(freq));
    }
    return 0.0;
}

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

fn extractField(plan: []const u8, key: []const u8) []const u8 {
    var it = std.mem.splitScalar(u8, plan, '\n');
    while (it.next()) |line| {
        const tr = std.mem.trim(u8, line, " \r\t");
        if (std.mem.startsWith(u8, tr, key)) {
            const rest = tr[key.len..];
            if (rest.len > 0 and rest[0] == ':') return std.mem.trim(u8, rest[1..], " \r\t\"'");
        }
    }
    return "N/A";
}

pub fn runMusicPipeline(
    a: std.mem.Allocator,
    univ_dir: [*:0]const u8,
    lm_xdna: [*:0]const u8,
    dspark_xdna_opt: ?[*:0]const u8,
    dit_xdna: []const u8,
    decoder_dir: []const u8,
    out_wav: []const u8,
    caption: []const u8,
    lyrics: []const u8,
    duration_s: usize,
    sampler: adit.Sampler,
    steps: usize,
    seed: u64,
    state_opt: ?*MusicJobState,
) !void {
    if (state_opt) |st| st.setProgress("loading", 2, "Loading models...");
    var eng = try StudioEngines.init(a, univ_dir, lm_xdna, dspark_xdna_opt, dit_xdna, decoder_dir);
    defer eng.deinit();
    try runMusicWithEngines(a, &eng, out_wav, caption, lyrics, duration_s, sampler, steps, seed, "auto", "auto", "auto", state_opt);
}

pub fn runMusicWithEngines(
    a: std.mem.Allocator,
    eng: *StudioEngines,
    out_wav: []const u8,
    caption: []const u8,
    lyrics: []const u8,
    duration_s: usize,
    sampler: adit.Sampler,
    steps: usize,
    seed: u64,
    bpm_override: []const u8,
    key_override: []const u8,
    lang_override: []const u8,
    state_opt: ?*MusicJobState,
) !void {
    var freq: i64 = 0;
    if (comptime hrx.is_supported) _ = win.QueryPerformanceFrequency(&freq);
    const t0 = nowUs(freq);
    const lm = eng.lm;
    const dspark = eng.dspark;
    lm.reset();
    if (dspark) |d| d.reset();

    if (state_opt) |st| {
        st.lock();
        st.backend_lm = if (lm.npu_ok) "XDNA 2 NPU" else "Zen 5 AVX-512";
        st.backend_dit = eng.dit.backend_name;
        st.backend_vae = eng.vae.backend_name;
        st.unlock();
        st.setProgress("plan", 5, "Stage 1: Planning song structure...");
    }

    var rng = std.Random.DefaultPrng.init(seed);
    const user_prompt = try std.fmt.allocPrint(a, "# Caption\n{s}\n\n# Lyric\n{s}\n", .{ caption, lyrics });
    defer a.free(user_prompt);

    const im_start_id: u32 = lm.tok.im_start_id orelse 248045;
    var pids: std.ArrayList(u32) = .empty;
    defer pids.deinit(a);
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

    var pos: usize = 0;
    lm.prefillBatch(pids.items, pos, null);
    pos += pids.items.len;

    var plan_txt: std.ArrayList(u8) = .empty;
    defer plan_txt.deinit(a);
    var pt: usize = 0;
    while (pt < 512) : (pt += 1) {
        lm.computeLogits(lm.cur[0..2048], false);
        const nt = sampleLogits(&rng, lm.logits, 0, lm.vocab_size - 1, null, &.{}, 1.0, 30, 0.9, 1.0, 0);
        if (nt == lm.eos_id or nt == lm.im_end_id) break;
        try plan_txt.appendSlice(a, lm.tok.decodeToken(nt));
        lm.stepToken(nt, pos, null);
        pos += 1;
        if (std.mem.indexOf(u8, plan_txt.items, "</think>") != null) break;
    }
    if (std.mem.indexOf(u8, plan_txt.items, "</think>")) |ei| {
        plan_txt.shrinkRetainingCapacity(ei + "</think>".len);
    } else {
        try plan_txt.appendSlice(a, "\n</think>");
    }

    // Rewrite duration (+ optional bpm/keyscale overrides) in plan
    var new_plan: std.ArrayList(u8) = .empty;
    defer new_plan.deinit(a);
    var pit = std.mem.splitScalar(u8, plan_txt.items, '\n');
    while (pit.next()) |line| {
        if (new_plan.items.len > 0) try new_plan.append(a, '\n');
        const tr = std.mem.trim(u8, line, " \r\t");
        if (std.mem.startsWith(u8, tr, "duration:")) {
            const dl = try std.fmt.allocPrint(a, "duration: {d}", .{duration_s});
            defer a.free(dl);
            try new_plan.appendSlice(a, dl);
        } else if (bpm_override.len > 0 and !std.mem.eql(u8, bpm_override, "auto") and std.mem.startsWith(u8, tr, "bpm:")) {
            const bl = try std.fmt.allocPrint(a, "bpm: {s}", .{bpm_override});
            defer a.free(bl);
            try new_plan.appendSlice(a, bl);
        } else if (key_override.len > 0 and !std.mem.eql(u8, key_override, "auto") and std.mem.startsWith(u8, tr, "keyscale:")) {
            const kl = try std.fmt.allocPrint(a, "keyscale: {s}", .{key_override});
            defer a.free(kl);
            try new_plan.appendSlice(a, kl);
        } else {
            try new_plan.appendSlice(a, line);
        }
    }
    plan_txt.clearRetainingCapacity();
    try plan_txt.appendSlice(a, new_plan.items);
    if (state_opt) |st| st.setPlan(plan_txt.items);

    const plan_bpm = extractField(plan_txt.items, "bpm");
    const plan_ts = extractField(plan_txt.items, "timesignature");
    const plan_key = extractField(plan_txt.items, "keyscale");
    const plan_lang = extractField(plan_txt.items, "language");
    const vlang = if (lang_override.len > 0 and !std.mem.eql(u8, lang_override, "auto"))
        lang_override
    else if (std.mem.eql(u8, lyrics, "[Instrumental]"))
        "zxx"
    else if (std.mem.eql(u8, plan_lang, "N/A") or std.mem.eql(u8, plan_lang, "unknown"))
        "en"
    else
        plan_lang;

    // Stage 2: Music tokens
    if (state_opt) |st| st.setProgress("music", 15, "Stage 2: Generating music tokens...");
    lm.reset();
    if (dspark) |d| d.reset();
    pos = 0;
    const s2_user = try std.fmt.allocPrint(a, "{s}\n\n# Reference\nnone\nuse_abc: false", .{user_prompt});
    defer a.free(s2_user);
    var s2_pids: std.ArrayList(u32) = .empty;
    defer s2_pids.deinit(a);
    try s2_pids.append(a, im_start_id);
    try lm.tok.encodeText("system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:", &s2_pids);
    try s2_pids.append(a, lm.im_end_id);
    try lm.tok.encodeText("\n", &s2_pids);
    try s2_pids.append(a, im_start_id);
    try lm.tok.encodeText("user\n", &s2_pids);
    try lm.tok.encodeText(s2_user, &s2_pids);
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

    const t_mus0 = nowUs(freq);
    const max_music = duration_s * 25;
    var mus_ids: std.ArrayList(u32) = .empty;
    defer mus_ids.deinit(a);
    var mus_hist: std.ArrayList(u32) = .empty;
    defer mus_hist.deinit(a);

    const LmProgCtx = struct {
        st: *MusicJobState,
        t0_us: f64,
        freq: i64,
        fn cb(raw: ?*anyopaque, generated: usize, total: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw orelse return));
            const dt = @max((nowUs(c.freq) - c.t0_us) / 1e6, 1e-3);
            const tps = @as(f64, @floatFromInt(generated)) / dt;
            const pct: usize = @as(usize, 15) + @as(usize, @min(@as(usize, 29), (generated * 29) / @max(total, 1)));
            var dbuf: [128]u8 = undefined;
            const det = std.fmt.bufPrint(&dbuf, "Stage 2: Generating music tokens ({d}/{d} · {d:.1} tok/s)...", .{ generated, total, tps }) catch "Stage 2: Generating music tokens...";
            c.st.lock();
            c.st.music_tokens = generated;
            c.st.unique_tokens = generated;
            c.st.tok_per_s = tps;
            c.st.elapsed_s = dt;
            c.st.stage_pct = pct;
            const n = @min(det.len, c.st.stage_detail.len);
            @memcpy(c.st.stage_detail[0..n], det[0..n]);
            c.st.stage_detail_len = n;
            c.st.unlock();
        }
    };
    var lm_prog_ctx: LmProgCtx = .{ .st = state_opt orelse undefined, .t0_us = t_mus0, .freq = freq };

    var dspark_stats: adsp.SpeculativeStats = .{};
    if (dspark != null and lm.npu_ok) {
        const d = dspark.?;
        dspark_stats = try adsp.generateMusicTokensSpeculative(
            a,
            lm,
            d,
            &pos,
            max_music,
            &rng,
            &mus_hist,
            &mus_ids,
            1.0,
            100,
            0.95,
            1.2,
            50,
            if (state_opt != null) LmProgCtx.cb else null,
            if (state_opt != null) @ptrCast(&lm_prog_ctx) else null,
        );
    } else {
        for (0..max_music) |step_i| {
            lm.computeLogits(lm.cur[0..2048], true);
            const nt = sampleLogits(&rng, lm.logits, lm.music_first, lm.music_last, lm.eos_id, mus_hist.items, 1.0, 100, 0.95, 1.2, 50);
            if (nt == lm.eos_id) break;
            try mus_hist.append(a, nt);
            if (nt >= lm.music_first and nt <= lm.music_last) try mus_ids.append(a, nt - lm.music_first);
            lm.stepToken(nt, pos, null);
            pos += 1;
            if (state_opt != null and (step_i & 7) == 7) {
                LmProgCtx.cb(@ptrCast(&lm_prog_ctx), mus_ids.items.len, max_music);
            }
        }
    }
    const mus_s = (nowUs(freq) - t_mus0) / 1e6;
    if (state_opt) |st| {
        st.lock();
        st.music_tokens = mus_ids.items.len;
        st.unique_tokens = mus_ids.items.len;
        st.tok_per_s = @as(f64, @floatFromInt(mus_ids.items.len)) / @max(mus_s, 1e-6);
        st.unlock();
        st.setProgress("dit", 45, "Stage 3: Diffusion (BiDir Qwen3.5 DiT)...");
    }

    // Stage 3: DiT
    const cond = adit.ConditionMeta{
        .caption = caption,
        .lyrics = lyrics,
        .bpm = plan_bpm,
        .timesignature = plan_ts,
        .keyscale = plan_key,
        .vocal_language = vlang,
        .duration_seconds = @as(f64, @floatFromInt(mus_ids.items.len)) / 25.0,
    };
    const DitProgCtx = struct {
        st: *MusicJobState,
        fn cb(raw: ?*anyopaque, step: usize, total: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw orelse return));
            const pct: usize = @as(usize, 45) + @as(usize, @min(@as(usize, 34), (step * 34) / @max(total, 1)));
            var dbuf: [128]u8 = undefined;
            const det = std.fmt.bufPrint(&dbuf, "Stage 3: Diffusion step {d}/{d}...", .{ step, total }) catch "Stage 3: Diffusion...";
            c.st.setProgress("dit", pct, det);
        }
    };
    var dit_prog_ctx: DitProgCtx = .{ .st = state_opt orelse undefined };
    const t_dit0 = nowUs(freq);
    const latent = try eng.dit.generateLatentWithProgress(
        mus_ids.items,
        cond,
        sampler,
        steps,
        seed,
        null,
        if (state_opt != null) DitProgCtx.cb else null,
        if (state_opt != null) @ptrCast(&dit_prog_ctx) else null,
    );
    defer a.free(latent);
    const dit_s = (nowUs(freq) - t_dit0) / 1e6;

    // Stage 4: Audio VAE
    if (state_opt) |st| st.setProgress("vae", 80, "Stage 4: Decoding 48 kHz stereo WAV...");
    const VaeProgCtx = struct {
        st: *MusicJobState,
        fn cb(raw: ?*anyopaque, done_chunks: usize, total_chunks: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw orelse return));
            const pct: usize = @as(usize, 80) + @as(usize, @min(@as(usize, 18), (done_chunks * 18) / @max(total_chunks, 1)));
            var dbuf: [128]u8 = undefined;
            const det = std.fmt.bufPrint(&dbuf, "Stage 4: Decoding stereo audio ({d}/{d})...", .{ done_chunks, total_chunks }) catch "Stage 4: Decoding stereo audio...";
            c.st.setProgress("vae", pct, det);
        }
    };
    var vae_prog_ctx: VaeProgCtx = .{ .st = state_opt orelse undefined };
    const t_vae0 = nowUs(freq);
    var audio = try eng.vae.decodeLatentWithProgress(
        latent,
        mus_ids.items.len,
        if (state_opt != null) VaeProgCtx.cb else null,
        if (state_opt != null) @ptrCast(&vae_prog_ctx) else null,
    );
    defer audio.deinit(a);
    const vae_s = (nowUs(freq) - t_vae0) / 1e6;
    try avae.writeWavStereo16(out_wav, audio.left, audio.right, avae.SAMPLE_RATE);

    const total_s = (nowUs(freq) - t0) / 1e6;
    std.debug.print("[music] lm={s} music={d}tok ({d:.2}s, {d:.2} tok/s) | dit={s} ({d:.2}s) | vae={s} ({d:.2}s) | total={d:.2}s\n", .{
        if (lm.npu_ok) "XDNA2-NPU" else "Zen5-CPU",
        mus_ids.items.len,
        mus_s,
        @as(f64, @floatFromInt(mus_ids.items.len)) / @max(mus_s, 1e-6),
        eng.dit.backend_name,
        dit_s,
        eng.vae.backend_name,
        vae_s,
        total_s,
    });
    if (dspark_stats.rounds > 0) {
        std.debug.print("[music] dspark: acc={d}/{d} ({d:.1}%) | {d:.2} tok/round\n", .{
            dspark_stats.accepted,
            dspark_stats.drafted,
            100.0 * @as(f64, @floatFromInt(dspark_stats.accepted)) / @as(f64, @floatFromInt(dspark_stats.drafted)),
            @as(f64, @floatFromInt(dspark_stats.accepted + dspark_stats.rounds)) / @as(f64, @floatFromInt(dspark_stats.rounds)),
        });
    }

    if (state_opt) |st| {
        st.lock();
        st.elapsed_s = total_s;
        const wn = @min(out_wav.len, st.last_wav_path.len);
        @memcpy(st.last_wav_path[0..wn], out_wav[0..wn]);
        st.last_wav_len = wn;
        st.generation_id += 1;
        if (st.n_takes < st.takes.len) {
            var tk = &st.takes[st.n_takes];
            tk.id = st.generation_id;
            const cn = @min(caption.len, tk.caption.len);
            @memcpy(tk.caption[0..cn], caption[0..cn]);
            tk.caption_len = cn;
            const bn = @min(plan_bpm.len, tk.bpm.len);
            @memcpy(tk.bpm[0..bn], plan_bpm[0..bn]);
            tk.bpm_len = bn;
            const kn = @min(plan_key.len, tk.key.len);
            @memcpy(tk.key[0..kn], plan_key[0..kn]);
            tk.key_len = kn;
            tk.duration = duration_s;
            tk.tokens = mus_ids.items.len;
            tk.elapsed_s = total_s;
            const twn = @min(out_wav.len, tk.wav_path.len);
            @memcpy(tk.wav_path[0..twn], out_wav[0..twn]);
            tk.wav_len = twn;
            st.n_takes += 1;
        }
        st.stage_pct = 100;
        const done_msg = "Done! Ready for next take (0 ms reload)";
        @memcpy(st.stage_detail[0..done_msg.len], done_msg);
        st.stage_detail_len = done_msg.len;
        st.status = "done";
        st.unlock();
    }
}

const ws = if (hrx.is_windows) struct {
    pub const SOCKET = usize;
    pub const INVALID_SOCKET: SOCKET = std.math.maxInt(SOCKET);
    pub const AF_INET: i32 = 2;
    pub const SOCK_STREAM: i32 = 1;
    pub const IPPROTO_TCP: i32 = 6;
    pub const SOL_SOCKET: i32 = 0xFFFF;
    pub const SO_REUSEADDR: i32 = 0x0004;
    pub const WSAData = extern struct { wVersion: u16, wHighVersion: u16, iMaxSockets: u16, iMaxUdpDg: u16, lpVendorInfo: ?[*]u8, szDescription: [257]u8, szSystemStatus: [129]u8 };
    pub const SockAddrIn = extern struct { sin_family: u16, sin_port: u16, sin_addr: [4]u8, sin_zero: [8]u8 = @splat(0) };
    pub extern "ws2_32" fn WSAStartup(wVersionRequested: u16, lpWSAData: *WSAData) callconv(.winapi) i32;
    pub extern "ws2_32" fn socket(af: i32, sock_type: i32, protocol: i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn setsockopt(s: SOCKET, level: i32, optname: i32, optval: [*]const u8, optlen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn bind(s: SOCKET, addr: *const SockAddrIn, namelen: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn listen(s: SOCKET, backlog: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn accept(s: SOCKET, addr: ?*SockAddrIn, addrlen: ?*i32) callconv(.winapi) SOCKET;
    pub extern "ws2_32" fn recv(s: SOCKET, buf: [*]u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn send(s: SOCKET, buf: [*]const u8, len: i32, flags: i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn closesocket(s: SOCKET) callconv(.winapi) i32;
    pub extern "ws2_32" fn htons(hostshort: u16) callconv(.winapi) u16;
} else struct {
    pub const SOCKET = i32;
    pub const INVALID_SOCKET: SOCKET = -1;
    pub const AF_INET: i32 = 2;
    pub const SOCK_STREAM: i32 = 1;
    pub const IPPROTO_TCP: i32 = 6;
    pub const SOL_SOCKET: i32 = 1;
    pub const SO_REUSEADDR: i32 = 2;
    pub const SockAddrIn = extern struct { sin_family: u16, sin_port: u16, sin_addr: [4]u8, sin_zero: [8]u8 = @splat(0) };
    extern "c" fn socket(af: c_int, sock_type: c_int, protocol: c_int) c_int;
    extern "c" fn setsockopt(s: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
    extern "c" fn bind(s: c_int, addr: *const SockAddrIn, namelen: u32) c_int;
    extern "c" fn listen(s: c_int, backlog: c_int) c_int;
    extern "c" fn accept(s: c_int, addr: ?*SockAddrIn, addrlen: ?*u32) c_int;
    extern "c" fn recv(s: c_int, buf: [*]u8, len: usize, flags: c_int) isize;
    extern "c" fn send(s: c_int, buf: [*]const u8, len: usize, flags: c_int) isize;
    extern "c" fn close(fd: c_int) c_int;
    pub fn closesocket(s: SOCKET) i32 {
        return close(s);
    }
    pub fn htons(x: u16) u16 {
        return @byteSwap(x);
    }
};

fn sendAll(sock: ws.SOCKET, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const chunk = @min(data.len - off, 65536);
        const n = ws.send(sock, data.ptr + off, @intCast(chunk), 0);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

fn recvFullHttpReq(cli: ws.SOCKET, buf: []u8) ?[]const u8 {
    var total: usize = 0;
    var hdr_end: ?usize = null;
    var content_len: usize = 0;
    var sent_100 = false;

    while (total < buf.len) {
        const n = ws.recv(cli, buf.ptr + total, @intCast(buf.len - total), 0);
        if (n <= 0) break;
        total += @intCast(n);

        if (hdr_end == null) {
            if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n")) |idx| {
                hdr_end = idx + 4;
                const hdrs = buf[0..idx];
                var it = std.mem.splitSequence(u8, hdrs, "\r\n");
                while (it.next()) |line| {
                    if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
                        const v = std.mem.trim(u8, line["content-length:".len..], " \t");
                        content_len = std.fmt.parseInt(usize, v, 10) catch 0;
                    } else if (!sent_100 and std.ascii.startsWithIgnoreCase(line, "expect:") and std.ascii.eqlIgnoreCase(std.mem.trim(u8, line["expect:".len..], " \t"), "100-continue")) {
                        sendAll(cli, "HTTP/1.1 100 Continue\r\n\r\n");
                        sent_100 = true;
                    }
                }
            }
        }
        if (hdr_end) |he| {
            if (total >= he + content_len) break;
        }
    }
    return if (total > 0) buf[0..total] else null;
}

fn jsonStrField(obj: std.json.ObjectMap, key: []const u8, fallback: []const u8) []const u8 {
    const v = obj.get(key) orelse return fallback;
    return if (v == .string) v.string else fallback;
}

fn jsonUsizeField(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i > 0) @intCast(i) else fallback,
        .float => |f| if (f > 0) @intFromFloat(f) else fallback,
        else => fallback,
    };
}

fn jsonU64Field(obj: std.json.ObjectMap, key: []const u8, fallback: u64) u64 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else fallback,
        .float => |f| if (f >= 0) @intFromFloat(f) else fallback,
        else => fallback,
    };
}

pub fn serveMusicStudio(
    a: std.mem.Allocator,
    univ_dir: [*:0]const u8,
    lm_xdna: [*:0]const u8,
    dspark_xdna_opt: ?[*:0]const u8,
    dit_xdna: []const u8,
    decoder_dir: []const u8,
    host: []const u8,
    port: u16,
) !void {
    if (comptime hrx.is_windows) {
        var wsa: ws.WSAData = undefined;
        _ = ws.WSAStartup(0x0202, &wsa);
    }
    const srv = ws.socket(ws.AF_INET, ws.SOCK_STREAM, ws.IPPROTO_TCP);
    if (srv == ws.INVALID_SOCKET) return error.SocketFailed;
    defer _ = ws.closesocket(srv);

    const one: i32 = 1;
    _ = ws.setsockopt(srv, ws.SOL_SOCKET, ws.SO_REUSEADDR, @ptrCast(&one), @sizeOf(i32));
    var addr = ws.SockAddrIn{
        .sin_family = ws.AF_INET,
        .sin_port = ws.htons(port),
        .sin_addr = .{ 127, 0, 0, 1 },
    };
    _ = host;
    if (ws.bind(srv, &addr, @sizeOf(ws.SockAddrIn)) != 0) return error.BindFailed;
    if (ws.listen(srv, 16) != 0) return error.ListenFailed;

    var freq: i64 = 0;
    if (comptime hrx.is_supported) _ = win.QueryPerformanceFrequency(&freq);
    const t_boot0 = nowUs(freq);
    std.Io.Dir.cwd().createDir(std.Io.Threaded.global_single_threaded.io(), "trihelix_takes", .default_dir) catch {};

    std.debug.print("TriHelix Music Studio: warm-loading models...\n", .{});
    var eng = try StudioEngines.init(a, univ_dir, lm_xdna, dspark_xdna_opt, dit_xdna, decoder_dir);
    defer eng.deinit();
    const boot_ms: u64 = @intFromFloat((nowUs(freq) - t_boot0) / 1000.0);

    var state = MusicJobState{
        .load_ms = boot_ms,
        .backend_lm = if (eng.lm.npu_ok) "XDNA 2 NPU" else "Zen 5 AVX-512",
        .backend_dit = eng.dit.backend_name,
        .backend_vae = eng.vae.backend_name,
    };
    const ready_msg = "Ready (warm-loaded · 0 ms reload)";
    @memcpy(state.stage_detail[0..ready_msg.len], ready_msg);
    state.stage_detail_len = ready_msg.len;

    std.debug.print("TriHelix Music Studio listening on http://127.0.0.1:{d}/ (loaded in {d} ms | Powered by ACE Music https://acemusic.ai)\n", .{ port, boot_ms });
    var req_buf: [65536]u8 = undefined;

    while (true) {
        const cli = ws.accept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        defer _ = ws.closesocket(cli);

        const req = recvFullHttpReq(cli, &req_buf) orelse continue;

        if (std.mem.startsWith(u8, req, "GET / ") or std.mem.startsWith(u8, req, "GET /index.html")) {
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{STUDIO_HTML.len}) catch continue;
            sendAll(cli, hdr);
            sendAll(cli, STUDIO_HTML);
        } else if (std.mem.startsWith(u8, req, "GET /health")) {
            const body = "{\"status\":\"ok\",\"engine\":\"trihelix-music\"}";
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
            sendAll(cli, hdr);
            sendAll(cli, body);
        } else if (std.mem.startsWith(u8, req, "GET /api/status")) {
            state.lock();
            const st_s = state.status;
            const pct = state.stage_pct;
            const det = state.stage_detail[0..state.stage_detail_len];
            const blm = state.backend_lm;
            const bdit = state.backend_dit;
            const bvae = state.backend_vae;
            const lms = state.load_ms;
            const mt = state.music_tokens;
            const ut = state.unique_tokens;
            const tps = state.tok_per_s;
            const es = state.elapsed_s;
            const gid = state.generation_id;
            state.unlock();
            var jbuf: [1536]u8 = undefined;
            const body = std.fmt.bufPrint(&jbuf, "{{\"status\":\"{s}\",\"stage_pct\":{d},\"stage_detail\":\"{s}\",\"backend_lm\":\"{s}\",\"backend_dit\":\"{s}\",\"backend_vae\":\"{s}\",\"load_ms\":{d},\"music_tokens\":{d},\"unique_tokens\":{d},\"tok_per_s\":{d:.2},\"elapsed_s\":{d:.2},\"generation_id\":{d}}}", .{ st_s, pct, det, blm, bdit, bvae, lms, mt, ut, tps, es, gid }) catch continue;
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
            sendAll(cli, hdr);
            sendAll(cli, body);
        } else if (std.mem.startsWith(u8, req, "GET /v1/models") or std.mem.startsWith(u8, req, "GET /models ")) {
            const body = "{\"object\":\"list\",\"data\":[{\"id\":\"ace-step-1.5\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"trihelix\":{\"engine\":\"xdna2-npu+vulkan-igpu\",\"capabilities\":[\"music\",\"audio\"],\"recommended_role\":\"music-studio\"}}]}";
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
            sendAll(cli, hdr);
            sendAll(cli, body);
        } else if (std.mem.startsWith(u8, req, "GET /api/history")) {
            var hbuf: std.ArrayList(u8) = .empty;
            defer hbuf.deinit(a);
            hbuf.append(a, '[') catch continue;
            state.lock();
            for (0..state.n_takes) |ti| {
                const tk = &state.takes[ti];
                if (ti > 0) hbuf.append(a, ',') catch {};
                const item = std.fmt.allocPrint(a, "{{\"id\":{d},\"caption\":\"{s}\",\"bpm\":\"{s}\",\"key\":\"{s}\",\"duration\":{d},\"tokens\":{d},\"elapsed_s\":{d:.2}}}", .{
                    tk.id,
                    tk.caption[0..tk.caption_len],
                    tk.bpm[0..tk.bpm_len],
                    tk.key[0..tk.key_len],
                    tk.duration,
                    tk.tokens,
                    tk.elapsed_s,
                }) catch continue;
                defer a.free(item);
                hbuf.appendSlice(a, item) catch {};
            }
            state.unlock();
            hbuf.append(a, ']') catch continue;
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{hbuf.items.len}) catch continue;
            sendAll(cli, hdr);
            sendAll(cli, hbuf.items);
        } else if (std.mem.startsWith(u8, req, "POST /api/generate")) {
            if (state.busy.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
                const body = "{\"error\":\"busy\",\"started\":false}";
                var hdr_buf: [256]u8 = undefined;
                const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 409 Conflict\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
                sendAll(cli, hdr);
                sendAll(cli, body);
                continue;
            }
            if (std.mem.indexOf(u8, req, "\r\n\r\n")) |body_off| {
                const jbody = req[body_off + 4 ..];
                const parsed = std.json.parseFromSlice(std.json.Value, a, jbody, .{}) catch null;
                if (parsed) |p| {
                    if (p.value != .object) {
                        p.deinit();
                        state.busy.store(0, .release);
                    } else {
                        const obj = p.value.object;
                        const cap = a.dupe(u8, jsonStrField(obj, "caption", "Upbeat indie pop-rock")) catch {
                            p.deinit();
                            state.busy.store(0, .release);
                            continue;
                        };
                        const inst = if (obj.get("instrumental")) |v| (v == .bool and v.bool) else false;
                        const lyr = a.dupe(u8, if (inst) "[Instrumental]" else jsonStrField(obj, "lyrics", "[Instrumental]")) catch {
                            a.free(cap);
                            p.deinit();
                            state.busy.store(0, .release);
                            continue;
                        };
                        const dur: usize = @min(120, @max(5, jsonUsizeField(obj, "duration", 20)));
                        const steps: usize = @min(50, @max(4, jsonUsizeField(obj, "steps", 15)));
                        const seed: u64 = jsonU64Field(obj, "seed", 2026);
                        const samp_s = jsonStrField(obj, "sampler", "ab3");
                        const samp: adit.Sampler = if (std.mem.eql(u8, samp_s, "midpoint")) .midpoint else .ab3;
                        const bpm_ov = a.dupe(u8, jsonStrField(obj, "bpm", "auto")) catch {
                            a.free(cap);
                            a.free(lyr);
                            p.deinit();
                            state.busy.store(0, .release);
                            continue;
                        };
                        const key_ov = a.dupe(u8, jsonStrField(obj, "keyscale", "auto")) catch {
                            a.free(cap);
                            a.free(lyr);
                            a.free(bpm_ov);
                            p.deinit();
                            state.busy.store(0, .release);
                            continue;
                        };
                        const lang_ov = a.dupe(u8, jsonStrField(obj, "language", "auto")) catch {
                            a.free(cap);
                            a.free(lyr);
                            a.free(bpm_ov);
                            a.free(key_ov);
                            p.deinit();
                            state.busy.store(0, .release);
                            continue;
                        };
                        p.deinit();

                        const JobCtx = struct {
                            a: std.mem.Allocator,
                            eng: *StudioEngines,
                            cap: []u8,
                            lyr: []u8,
                            bpm_ov: []u8,
                            key_ov: []u8,
                            lang_ov: []u8,
                            dur: usize,
                            samp: adit.Sampler,
                            steps: usize,
                            seed: u64,
                            st: *MusicJobState,
                            fn run(c: *@This()) void {
                                defer c.st.busy.store(0, .release);
                                defer c.a.free(c.cap);
                                defer c.a.free(c.lyr);
                                defer c.a.free(c.bpm_ov);
                                defer c.a.free(c.key_ov);
                                defer c.a.free(c.lang_ov);
                                defer c.a.destroy(c);
                                c.st.lock();
                                const next_id = c.st.generation_id + 1;
                                c.st.unlock();
                                var pbuf: [128]u8 = undefined;
                                const out_p = std.fmt.bufPrint(&pbuf, "trihelix_takes/take_{d}.wav", .{next_id}) catch "trihelix_takes/take_latest.wav";
                                runMusicWithEngines(c.a, c.eng, out_p, c.cap, c.lyr, c.dur, c.samp, c.steps, c.seed, c.bpm_ov, c.key_ov, c.lang_ov, c.st) catch {
                                    c.st.setProgress("error", 0, "Generation failed");
                                };
                            }
                        };
                        const jc = a.create(JobCtx) catch {
                            state.busy.store(0, .release);
                            continue;
                        };
                        jc.* = .{ .a = a, .eng = &eng, .cap = cap, .lyr = lyr, .bpm_ov = bpm_ov, .key_ov = key_ov, .lang_ov = lang_ov, .dur = dur, .samp = samp, .steps = steps, .seed = seed, .st = &state };
                        const th = std.Thread.spawn(.{}, JobCtx.run, .{jc}) catch {
                            state.busy.store(0, .release);
                            continue;
                        };
                        th.detach();
                    }
                } else {
                    state.busy.store(0, .release);
                }
            } else {
                state.busy.store(0, .release);
            }
            const body = "{\"started\":true}";
            var hdr_buf: [256]u8 = undefined;
            const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch continue;
            sendAll(cli, hdr);
            sendAll(cli, body);
        } else if (std.mem.startsWith(u8, req, "GET /api/audio")) {
            var wav_path_buf: [512]u8 = undefined;
            var wav_path: []const u8 = "";
            if (std.mem.indexOf(u8, req, "id=")) |id_pos| {
                const after = req[id_pos + 3 ..];
                var end_i: usize = 0;
                while (end_i < after.len and after[end_i] >= '0' and after[end_i] <= '9') : (end_i += 1) {}
                if (end_i > 0) {
                    const req_id = std.fmt.parseInt(u64, after[0..end_i], 10) catch 0;
                    state.lock();
                    for (0..state.n_takes) |ti| {
                        if (state.takes[ti].id == req_id) {
                            const n = state.takes[ti].wav_len;
                            @memcpy(wav_path_buf[0..n], state.takes[ti].wav_path[0..n]);
                            wav_path = wav_path_buf[0..n];
                            break;
                        }
                    }
                    state.unlock();
                }
            }
            if (wav_path.len == 0) {
                state.lock();
                if (state.last_wav_len > 0) {
                    @memcpy(wav_path_buf[0..state.last_wav_len], state.last_wav_path[0..state.last_wav_len]);
                    wav_path = wav_path_buf[0..state.last_wav_len];
                }
                state.unlock();
            }
            const io = std.Io.Threaded.global_single_threaded.io();
            if (wav_path.len > 0) {
                if (std.Io.Dir.cwd().openFile(io, wav_path, .{})) |f| {
                    var file = f;
                    defer file.close(io);
                    const stat = file.stat(io) catch continue;
                    const wav_bytes = a.alloc(u8, @intCast(stat.size)) catch continue;
                    defer a.free(wav_bytes);
                    _ = file.readPositionalAll(io, wav_bytes, 0) catch continue;
                    var hdr_buf: [256]u8 = undefined;
                    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{wav_bytes.len}) catch continue;
                    sendAll(cli, hdr);
                    sendAll(cli, wav_bytes);
                } else |_| {
                    sendAll(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            } else {
                sendAll(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        } else {
            sendAll(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
    }
}
