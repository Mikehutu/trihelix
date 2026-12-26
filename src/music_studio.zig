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
    key: [32]u8 = @splat(0),
    key_len: usize = 0,
    timesignature: [16]u8 = @splat(0),
    timesignature_len: usize = 0,
    language: [16]u8 = @splat(0),
    language_len: usize = 0,
    sampler: [16]u8 = @splat(0),
    sampler_len: usize = 0,
    seed: u64 = 2026,
    creativity: u8 = 60,
    duration: usize = 0,
    tokens: usize = 0,
    elapsed_s: f64 = 0.0,
    wav_path: [256]u8 = @splat(0),
    wav_len: usize = 0,
};

pub const MusicOptions = struct {
    bpm: []const u8 = "auto",
    keyscale: []const u8 = "auto",
    timesignature: []const u8 = "auto",
    language: []const u8 = "auto",
    creativity: u8 = 60,
};

pub const ValidatedMusicRequest = struct {
    caption: []const u8,
    lyrics: []const u8,
    instrumental: bool,
    duration: usize,
    steps: usize,
    seed: u64,
    sampler: adit.Sampler,
    sampler_str: []const u8,
    bpm: []const u8,
    keyscale: []const u8,
    timesignature: []const u8,
    language: []const u8,
    creativity: u8,
};

pub fn truncateUtf8Safe(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var end: usize = max_bytes;
    while (end > 0 and (s[end] & 0xC0) == 0x80) : (end -= 1) {}
    return s[0..end];
}

fn copyUtf8Truncated(dst: []u8, src: []const u8) usize {
    const sl = truncateUtf8Safe(src, dst.len);
    @memcpy(dst[0..sl.len], sl);
    return sl.len;
}

pub fn appendJsonStr(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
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
                    var ubuf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&ubuf, "\\u00{x:0>2}", .{ch}) catch "\\u0020";
                    try out.appendSlice(a, esc);
                } else {
                    try out.append(a, ch);
                }
            },
        }
    }
    try out.append(a, '"');
}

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
    plan_text: [2048]u8 = @splat(0),
    plan_len: usize = 0,
    active_timesignature: [16]u8 = @splat(0),
    active_timesignature_len: usize = 0,
    active_language: [16]u8 = @splat(0),
    active_language_len: usize = 0,
    active_sampler: [16]u8 = @splat(0),
    active_sampler_len: usize = 0,
    active_seed: u64 = 2026,
    active_creativity: u8 = 60,
    last_wav_path: [512]u8 = @splat(0),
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
        self.stage_detail_len = copyUtf8Truncated(&self.stage_detail, detail);
    }

    pub fn setPlan(self: *MusicJobState, plan: []const u8) void {
        self.lock();
        defer self.unlock();
        self.plan_len = copyUtf8Truncated(&self.plan_text, plan);
    }

    pub fn setActiveParams(
        self: *MusicJobState,
        ts: []const u8,
        lang: []const u8,
        samp: []const u8,
        seed: u64,
        creativity: u8,
    ) void {
        self.lock();
        defer self.unlock();
        self.active_timesignature_len = copyUtf8Truncated(&self.active_timesignature, ts);
        self.active_language_len = copyUtf8Truncated(&self.active_language, lang);
        self.active_sampler_len = copyUtf8Truncated(&self.active_sampler, samp);
        self.active_seed = seed;
        self.active_creativity = creativity;
    }

    pub fn recordTakeLocked(
        self: *MusicJobState,
        caption: []const u8,
        bpm: []const u8,
        key: []const u8,
        timesignature: []const u8,
        language: []const u8,
        sampler: []const u8,
        seed: u64,
        creativity: u8,
        duration_s: usize,
        tokens: usize,
        total_s: f64,
        out_wav: []const u8,
    ) void {
        if (self.n_takes >= self.takes.len) {
            std.mem.copyForwards(TakeRecord, self.takes[0 .. self.takes.len - 1], self.takes[1..]);
            self.n_takes = self.takes.len - 1;
        }
        var tk = &self.takes[self.n_takes];
        tk.* = .{};
        tk.id = self.generation_id;
        const isUnset = struct {
            fn f(raw: []const u8) bool {
                const s = std.mem.trim(u8, raw, " \t\r\n");
                return s.len == 0 or
                    std.ascii.eqlIgnoreCase(s, "n/a") or
                    std.ascii.eqlIgnoreCase(s, "unknown") or
                    std.ascii.eqlIgnoreCase(s, "und");
            }
        }.f;
        const norm_bpm = if (isUnset(bpm)) "auto" else (if (validateBpm(bpm)) |v| v else |_| "auto");
        const norm_key = if (isUnset(key)) "auto" else (if (validateKeyscale(key)) |v| v else |_| "auto");
        const norm_ts = if (isUnset(timesignature)) "auto" else (if (validateTimeSignature(timesignature)) |v| v else |_| "auto");
        const norm_lang = if (isUnset(language)) "auto" else (if (validateLanguage(language)) |v| v else |_| "auto");
        const norm_samp = if (validateSampler(sampler)) |_| sampler else |_| "ab3";
        tk.caption_len = copyUtf8Truncated(&tk.caption, caption);
        tk.bpm_len = copyUtf8Truncated(&tk.bpm, norm_bpm);
        tk.key_len = copyUtf8Truncated(&tk.key, norm_key);
        tk.timesignature_len = copyUtf8Truncated(&tk.timesignature, norm_ts);
        tk.language_len = copyUtf8Truncated(&tk.language, norm_lang);
        tk.sampler_len = copyUtf8Truncated(&tk.sampler, norm_samp);
        tk.seed = seed;
        tk.creativity = creativity;
        tk.duration = duration_s;
        tk.tokens = tokens;
        tk.elapsed_s = total_s;
        tk.wav_len = copyUtf8Truncated(&tk.wav_path, out_wav);
        self.n_takes += 1;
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
        const lm = try alm.AceMusicLmEngine.init(a, univ_dir, lm_xdna, 6400);
        errdefer lm.deinit();
        var dspark: ?*adsp.AceDsparkDrafter = null;
        if (dspark_xdna_opt) |dp| {
            const dp_s = std.mem.span(dp);
            if (!std.mem.eql(u8, dp_s, "none")) {
                dspark = try adsp.AceDsparkDrafter.init(a, dp, 6400);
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

pub const PlanFields = struct {
    bpm: []const u8 = "N/A",
    timesignature: []const u8 = "N/A",
    keyscale: []const u8 = "N/A",
    duration: []const u8 = "N/A",
    language: []const u8 = "N/A",
    caption: []const u8 = "N/A",
};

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

pub fn parsePlanFields(plan: []const u8) PlanFields {
    return .{
        .bpm = extractField(plan, "bpm"),
        .timesignature = extractField(plan, "timesignature"),
        .keyscale = extractField(plan, "keyscale"),
        .duration = extractField(plan, "duration"),
        .language = extractField(plan, "language"),
        .caption = extractField(plan, "caption"),
    };
}

fn appendSanitizedFieldValue(a: std.mem.Allocator, out: *std.ArrayList(u8), val: []const u8) !void {
    for (val) |ch| {
        if (ch == 0 or ch == '\n' or ch == '\r' or ch == ':') continue;
        try out.append(a, ch);
    }
}

pub fn rewritePlan(
    a: std.mem.Allocator,
    raw_plan: []const u8,
    duration_s: usize,
    bpm_override: []const u8,
    key_override: []const u8,
    ts_override: []const u8,
    lang_override: []const u8,
) ![]u8 {
    const end_pos = std.mem.indexOf(u8, raw_plan, "</think>") orelse raw_plan.len;
    const body = raw_plan[0..end_pos];

    const has_bpm = bpm_override.len > 0 and !std.mem.eql(u8, bpm_override, "auto");
    const has_key = key_override.len > 0 and !std.mem.eql(u8, key_override, "auto");
    const has_ts = ts_override.len > 0 and !std.mem.eql(u8, ts_override, "auto");
    const has_lang = lang_override.len > 0 and !std.mem.eql(u8, lang_override, "auto");

    var saw_duration = false;
    var saw_bpm = false;
    var saw_key = false;
    var saw_ts = false;
    var saw_lang = false;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);

    var pit = std.mem.splitScalar(u8, body, '\n');
    while (pit.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const tr = std.mem.trim(u8, line, " \t");
        if (tr.len == 0 and out.items.len == 0) continue;
        if (std.mem.startsWith(u8, tr, "duration:")) {
            if (out.items.len > 0) try out.append(a, '\n');
            var dbuf: [48]u8 = undefined;
            const dl = std.fmt.bufPrint(&dbuf, "duration: {d}", .{duration_s}) catch unreachable;
            try out.appendSlice(a, dl);
            saw_duration = true;
        } else if (std.mem.startsWith(u8, tr, "bpm:")) {
            if (out.items.len > 0) try out.append(a, '\n');
            if (has_bpm) {
                try out.appendSlice(a, "bpm: ");
                try appendSanitizedFieldValue(a, &out, bpm_override);
            } else {
                try out.appendSlice(a, line);
            }
            saw_bpm = true;
        } else if (std.mem.startsWith(u8, tr, "keyscale:")) {
            if (out.items.len > 0) try out.append(a, '\n');
            if (has_key) {
                try out.appendSlice(a, "keyscale: ");
                try appendSanitizedFieldValue(a, &out, key_override);
            } else {
                try out.appendSlice(a, line);
            }
            saw_key = true;
        } else if (std.mem.startsWith(u8, tr, "timesignature:")) {
            if (out.items.len > 0) try out.append(a, '\n');
            if (has_ts) {
                try out.appendSlice(a, "timesignature: ");
                try appendSanitizedFieldValue(a, &out, ts_override);
            } else {
                try out.appendSlice(a, line);
            }
            saw_ts = true;
        } else if (std.mem.startsWith(u8, tr, "language:")) {
            if (out.items.len > 0) try out.append(a, '\n');
            if (has_lang) {
                try out.appendSlice(a, "language: ");
                try appendSanitizedFieldValue(a, &out, lang_override);
            } else {
                try out.appendSlice(a, line);
            }
            saw_lang = true;
        } else if (tr.len > 0) {
            if (out.items.len > 0) try out.append(a, '\n');
            try out.appendSlice(a, line);
        }
    }

    if (!saw_duration) {
        if (out.items.len > 0) try out.append(a, '\n');
        var dbuf: [48]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&dbuf, "duration: {d}", .{duration_s}) catch unreachable);
    }
    if (!saw_bpm and has_bpm) {
        if (out.items.len > 0) try out.append(a, '\n');
        try out.appendSlice(a, "bpm: ");
        try appendSanitizedFieldValue(a, &out, bpm_override);
    }
    if (!saw_key and has_key) {
        if (out.items.len > 0) try out.append(a, '\n');
        try out.appendSlice(a, "keyscale: ");
        try appendSanitizedFieldValue(a, &out, key_override);
    }
    if (!saw_ts and has_ts) {
        if (out.items.len > 0) try out.append(a, '\n');
        try out.appendSlice(a, "timesignature: ");
        try appendSanitizedFieldValue(a, &out, ts_override);
    }
    if (!saw_lang and has_lang) {
        if (out.items.len > 0) try out.append(a, '\n');
        try out.appendSlice(a, "language: ");
        try appendSanitizedFieldValue(a, &out, lang_override);
    }

    if (out.items.len > 0) try out.append(a, '\n');
    try out.appendSlice(a, "</think>");
    return out.toOwnedSlice(a);
}

pub fn creativityToSampling(creativity: u8) struct { stage1_temp: f32, stage2_temp: f32, stage2_top_p: f32 } {
    const clamped: u8 = @min(creativity, 100);
    const c: f32 = @as(f32, @floatFromInt(clamped)) / 100.0;
    const s2_temp: f32 = 0.55 + 0.75 * c;
    const s2_top_p: f32 = 0.89 + 0.10 * c;
    const s1_temp: f32 = std.math.clamp(s2_temp, 0.75, 1.15);
    return .{
        .stage1_temp = s1_temp,
        .stage2_temp = s2_temp,
        .stage2_top_p = s2_top_p,
    };
}

fn isAsciiOnly(s: []const u8) bool {
    for (s) |b| {
        if (b >= 0x80) return false;
    }
    return true;
}

pub fn resolveVocalLanguage(
    lang_override: []const u8,
    plan_lang: []const u8,
    caption: []const u8,
    lyrics: []const u8,
    instrumental: bool,
) []const u8 {
    if (instrumental or std.mem.eql(u8, lyrics, "[Instrumental]")) return "zxx";
    if (lang_override.len > 0 and !std.mem.eql(u8, lang_override, "auto")) return lang_override;
    if (std.mem.eql(u8, plan_lang, "N/A") or std.mem.eql(u8, plan_lang, "unknown")) {
        return if (isAsciiOnly(caption) and isAsciiOnly(lyrics)) "en" else "und";
    }
    return plan_lang;
}

pub const ValidationError = error{
    EmptyCaption,
    CaptionTooLong,
    InvalidCaptionChars,
    LyricsTooLong,
    InvalidLyricsChars,
    InvalidDuration,
    InvalidSteps,
    InvalidSeed,
    InvalidSampler,
    InvalidTimeSignature,
    InvalidLanguage,
    InvalidBpm,
    InvalidKeyscale,
    InvalidCreativity,
    VocalLyricsWithInstrumentalLang,
    InvalidInstrumentalFlag,
    InvalidJson,
};

pub fn validationErrorMessage(err: ValidationError) []const u8 {
    return switch (err) {
        error.EmptyCaption => "Caption must be a non-empty string.",
        error.CaptionTooLong => "Caption must be at most 2000 bytes.",
        error.InvalidCaptionChars => "Caption contains invalid NUL bytes.",
        error.LyricsTooLong => "Lyrics must be at most 8000 bytes.",
        error.InvalidLyricsChars => "Lyrics contain invalid NUL bytes.",
        error.InvalidDuration => "Duration must be between 5 and 240 seconds.",
        error.InvalidSteps => "Steps must be between 4 and 50.",
        error.InvalidSeed => "Seed must be an integer >= 1.",
        error.InvalidSampler => "Sampler must be one of: ab3, midpoint, euler.",
        error.InvalidTimeSignature => "Time signature must be one of: auto, 4/4, 3/4, 6/8, 2/4, 5/4, 7/8.",
        error.InvalidLanguage => "Language must be one of: auto, en, fi, es, fr, de, ja, zh, ko, zxx.",
        error.InvalidBpm => "BPM must be 'auto' or an integer between 40 and 240.",
        error.InvalidKeyscale => "Keyscale must be 'auto' or <= 32 safe characters [A-Za-z0-9 #/b-].",
        error.InvalidCreativity => "Creativity must be a number between 0 and 100.",
        error.VocalLyricsWithInstrumentalLang => "Vocal lyrics cannot use language 'zxx' (Instrumental). Pick a vocal language or enable Instrumental.",
        error.InvalidInstrumentalFlag => "Instrumental flag must be a boolean.",
        error.InvalidJson => "Request body must be a valid JSON object.",
    };
}

pub fn samplerName(s: adit.Sampler) []const u8 {
    return switch (s) {
        .ab3 => "ab3",
        .midpoint => "midpoint",
        .euler => "euler",
    };
}

pub fn validateCaption(s: []const u8) ValidationError![]const u8 {
    if (s.len > 2000) return error.CaptionTooLong;
    if (std.mem.indexOfScalar(u8, s, 0) != null) return error.InvalidCaptionChars;
    if (std.mem.trim(u8, s, " \t\r\n").len == 0) return error.EmptyCaption;
    return s;
}

pub fn validateLyrics(s: []const u8) ValidationError![]const u8 {
    if (s.len > 8000) return error.LyricsTooLong;
    if (std.mem.indexOfScalar(u8, s, 0) != null) return error.InvalidLyricsChars;
    return s;
}

pub fn validateDuration(val: usize) ValidationError!usize {
    if (val < 5 or val > 240) return error.InvalidDuration;
    return val;
}

pub fn validateSteps(val: usize) ValidationError!usize {
    if (val < 4 or val > 50) return error.InvalidSteps;
    return val;
}

pub fn validateSeed(val: u64) ValidationError!u64 {
    if (val < 1) return error.InvalidSeed;
    return val;
}

pub fn validateSampler(s: []const u8) ValidationError!adit.Sampler {
    if (std.mem.eql(u8, s, "ab3")) return .ab3;
    if (std.mem.eql(u8, s, "midpoint")) return .midpoint;
    if (std.mem.eql(u8, s, "euler")) return .euler;
    return error.InvalidSampler;
}

pub fn validateTimeSignature(s: []const u8) ValidationError![]const u8 {
    const allowed = [_][]const u8{ "auto", "4/4", "3/4", "6/8", "2/4", "5/4", "7/8" };
    for (allowed) |cand| {
        if (std.mem.eql(u8, s, cand)) return cand;
    }
    return error.InvalidTimeSignature;
}

pub fn validateLanguage(s: []const u8) ValidationError![]const u8 {
    const allowed = [_][]const u8{ "auto", "en", "fi", "es", "fr", "de", "ja", "zh", "ko", "zxx" };
    for (allowed) |cand| {
        if (std.mem.eql(u8, s, cand)) return cand;
    }
    return error.InvalidLanguage;
}

pub fn validateBpm(s: []const u8) ValidationError![]const u8 {
    if (std.mem.eql(u8, s, "auto")) return "auto";
    if (s.len == 0 or s.len > 32) return error.InvalidBpm;
    for (s) |ch| {
        if (ch < '0' or ch > '9') return error.InvalidBpm;
    }
    const n = std.fmt.parseInt(u16, s, 10) catch return error.InvalidBpm;
    if (n < 40 or n > 240) return error.InvalidBpm;
    return s;
}

pub fn validateKeyscale(s: []const u8) ValidationError![]const u8 {
    if (std.mem.eql(u8, s, "auto")) return "auto";
    if (s.len == 0 or s.len > 32) return error.InvalidKeyscale;
    var has_non_space = false;
    for (s) |ch| {
        if (ch == 0 or ch == '\n' or ch == '\r' or ch == ':') return error.InvalidKeyscale;
        const ok = (ch >= 'A' and ch <= 'Z') or (ch >= 'a' and ch <= 'z') or (ch >= '0' and ch <= '9') or
            ch == ' ' or ch == '#' or ch == '/' or ch == '-';
        if (!ok) return error.InvalidKeyscale;
        if (ch != ' ') has_non_space = true;
    }
    if (!has_non_space) return error.InvalidKeyscale;
    return s;
}

pub fn validateCreativity(val: i64) ValidationError!u8 {
    if (val < 0 or val > 100) return error.InvalidCreativity;
    return @intCast(val);
}

pub fn validateMusicParams(
    caption: []const u8,
    lyrics_in: []const u8,
    instrumental: bool,
    duration: usize,
    steps: usize,
    seed: u64,
    sampler_s: []const u8,
    bpm: []const u8,
    keyscale: []const u8,
    timesignature: []const u8,
    language_in: []const u8,
    creativity: i64,
) ValidationError!ValidatedMusicRequest {
    const cap = try validateCaption(caption);
    const raw_lyr = try validateLyrics(lyrics_in);
    const dur = try validateDuration(duration);
    const stp = try validateSteps(steps);
    const sd = try validateSeed(seed);
    const samp = try validateSampler(sampler_s);
    const bpm_v = try validateBpm(bpm);
    const key_v = try validateKeyscale(keyscale);
    const ts_v = try validateTimeSignature(timesignature);
    const lang_v = try validateLanguage(language_in);
    const creat_v = try validateCreativity(creativity);

    const eff_lyr = if (instrumental) "[Instrumental]" else raw_lyr;
    const eff_lang = if (instrumental) "zxx" else lang_v;
    if (!instrumental and std.mem.eql(u8, eff_lang, "zxx")) {
        const tr = std.mem.trim(u8, eff_lyr, " \t\r\n");
        if (tr.len > 0 and !std.mem.eql(u8, tr, "[Instrumental]")) {
            return error.VocalLyricsWithInstrumentalLang;
        }
    }

    return .{
        .caption = cap,
        .lyrics = eff_lyr,
        .instrumental = instrumental,
        .duration = dur,
        .steps = stp,
        .seed = sd,
        .sampler = samp,
        .sampler_str = samplerName(samp),
        .bpm = bpm_v,
        .keyscale = key_v,
        .timesignature = ts_v,
        .language = eff_lang,
        .creativity = creat_v,
    };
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
    try runMusicPipelineWithOptions(a, univ_dir, lm_xdna, dspark_xdna_opt, dit_xdna, decoder_dir, out_wav, caption, lyrics, duration_s, sampler, steps, seed, .{}, state_opt);
}

pub fn runMusicPipelineWithOptions(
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
    opts: MusicOptions,
    state_opt: ?*MusicJobState,
) !void {
    if (state_opt) |st| st.setProgress("loading", 2, "Loading models...");
    var eng = try StudioEngines.init(a, univ_dir, lm_xdna, dspark_xdna_opt, dit_xdna, decoder_dir);
    defer eng.deinit();
    try runMusicWithEngines(a, &eng, out_wav, caption, lyrics, duration_s, sampler, steps, seed, opts, state_opt);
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
    opts: MusicOptions,
    state_opt: ?*MusicJobState,
) !void {
    const bpm_override = opts.bpm;
    const key_override = opts.keyscale;
    const ts_override = opts.timesignature;
    const lang_override = opts.language;
    const creativity = opts.creativity;
    const samp_params = creativityToSampling(creativity);
    const instrumental = std.mem.eql(u8, lyrics, "[Instrumental]");
    const effective_lyrics = if (instrumental) "[Instrumental]" else lyrics;
    const plan_lang_override = if (instrumental) "zxx" else lang_override;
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
    const user_prompt = try std.fmt.allocPrint(a, "# Caption\n{s}\n\n# Lyric\n{s}\n", .{ caption, effective_lyrics });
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
        const nt = sampleLogits(&rng, lm.logits, 0, lm.vocab_size - 1, null, &.{}, samp_params.stage1_temp, 30, 0.9, 1.0, 0);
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

    // Parse, override, and insert any missing keys before </think>
    const rewritten_plan = try rewritePlan(a, plan_txt.items, duration_s, bpm_override, key_override, ts_override, plan_lang_override);
    defer a.free(rewritten_plan);
    plan_txt.clearRetainingCapacity();
    try plan_txt.appendSlice(a, rewritten_plan);
    if (state_opt) |st| st.setPlan(plan_txt.items);

    const plan_fields = parsePlanFields(plan_txt.items);
    const plan_bpm = plan_fields.bpm;
    const plan_ts = plan_fields.timesignature;
    const plan_key = plan_fields.keyscale;
    const plan_lang = plan_fields.language;
    const vlang = resolveVocalLanguage(lang_override, plan_lang, caption, effective_lyrics, instrumental);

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
            samp_params.stage2_temp,
            100,
            samp_params.stage2_top_p,
            1.2,
            50,
            if (state_opt != null) LmProgCtx.cb else null,
            if (state_opt != null) @ptrCast(&lm_prog_ctx) else null,
        );
    } else {
        for (0..max_music) |step_i| {
            lm.computeLogits(lm.cur[0..2048], true);
            const nt = sampleLogits(&rng, lm.logits, lm.music_first, lm.music_last, lm.eos_id, mus_hist.items, samp_params.stage2_temp, 100, samp_params.stage2_top_p, 1.2, 50);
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
        .lyrics = effective_lyrics,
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
        st.last_wav_len = copyUtf8Truncated(&st.last_wav_path, out_wav);
        st.generation_id += 1;
        st.recordTakeLocked(
            caption,
            plan_bpm,
            plan_key,
            plan_ts,
            vlang,
            samplerName(sampler),
            seed,
            creativity,
            duration_s,
            mus_ids.items.len,
            total_s,
            out_wav,
        );
        st.stage_pct = 100;
        const done_msg = "Done! Ready for next take (0 ms reload)";
        st.stage_detail_len = copyUtf8Truncated(&st.stage_detail, done_msg);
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
    pub extern "ws2_32" fn getsockname(s: SOCKET, addr: *SockAddrIn, namelen: *i32) callconv(.winapi) i32;
    pub extern "ws2_32" fn htons(hostshort: u16) callconv(.winapi) u16;
    pub fn boundPort(s: SOCKET, fallback: u16) u16 {
        var sa: SockAddrIn = undefined;
        var slen: i32 = @sizeOf(SockAddrIn);
        if (getsockname(s, &sa, &slen) == 0) {
            const p = std.mem.bigToNative(u16, sa.sin_port);
            if (p > 0) return p;
        }
        return fallback;
    }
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
    extern "c" fn getsockname(s: c_int, addr: *SockAddrIn, namelen: *u32) c_int;
    pub fn closesocket(s: SOCKET) i32 {
        return close(s);
    }
    pub fn htons(x: u16) u16 {
        return @byteSwap(x);
    }
    pub fn boundPort(s: SOCKET, fallback: u16) u16 {
        var sa: SockAddrIn = undefined;
        var slen: u32 = @sizeOf(SockAddrIn);
        if (getsockname(s, &sa, &slen) == 0) {
            const p = std.mem.bigToNative(u16, sa.sin_port);
            if (p > 0) return p;
        }
        return fallback;
    }
};

pub const OwnedGeneratePayload = struct {
    cap: []u8,
    lyr: []u8,
    bpm_ov: []u8,
    key_ov: []u8,
    ts_ov: []u8,
    lang_ov: []u8,
    instrumental: bool,
    dur: usize,
    samp: adit.Sampler,
    steps: usize,
    seed: u64,
    creativity: u8,

    pub fn deinit(self: *const OwnedGeneratePayload, a: std.mem.Allocator) void {
        a.free(self.cap);
        a.free(self.lyr);
        a.free(self.bpm_ov);
        a.free(self.key_ov);
        a.free(self.ts_ov);
        a.free(self.lang_ov);
    }
};

fn parseJsonDuration(obj: std.json.ObjectMap) ValidationError!usize {
    const v = obj.get("duration") orelse return 20;
    return switch (v) {
        .integer => |i| blk: {
            if (i <= 0) return error.InvalidDuration;
            break :blk try validateDuration(@intCast(i));
        },
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f <= 0.0) return error.InvalidDuration;
            const rounded = @round(f);
            if (rounded < 5.0 or rounded > 240.0) return error.InvalidDuration;
            break :blk @intFromFloat(rounded);
        },
        else => error.InvalidDuration,
    };
}

fn parseJsonSteps(obj: std.json.ObjectMap) ValidationError!usize {
    const v = obj.get("steps") orelse return 15;
    return switch (v) {
        .integer => |i| blk: {
            if (i <= 0) return error.InvalidSteps;
            break :blk try validateSteps(@intCast(i));
        },
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f <= 0.0) return error.InvalidSteps;
            const rounded = @round(f);
            if (rounded < 4.0 or rounded > 50.0) return error.InvalidSteps;
            break :blk @intFromFloat(rounded);
        },
        else => error.InvalidSteps,
    };
}

fn parseJsonSeed(obj: std.json.ObjectMap) ValidationError!u64 {
    const v = obj.get("seed") orelse return 2026;
    return switch (v) {
        .integer => |i| blk: {
            if (i < 1) return error.InvalidSeed;
            break :blk @intCast(i);
        },
        else => error.InvalidSeed,
    };
}

fn parseJsonCreativity(obj: std.json.ObjectMap) ValidationError!i64 {
    const v = obj.get("creativity") orelse return 60;
    return switch (v) {
        .integer => |i| i,
        .float => |f| blk: {
            if (!std.math.isFinite(f) or f < 0.0 or f > 100.0) return error.InvalidCreativity;
            break :blk @intFromFloat(@round(f));
        },
        else => error.InvalidCreativity,
    };
}

pub fn parseGenerateJson(a: std.mem.Allocator, jbody: []const u8) !OwnedGeneratePayload {
    var parsed = std.json.parseFromSlice(std.json.Value, a, jbody, .{}) catch return error.InvalidJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidJson;
    const obj = parsed.value.object;

    const cap_v = obj.get("caption") orelse return error.EmptyCaption;
    if (cap_v != .string) return error.EmptyCaption;

    const inst: bool = if (obj.get("instrumental")) |v| switch (v) {
        .bool => |b| b,
        else => return error.InvalidInstrumentalFlag,
    } else false;

    const raw_lyr: []const u8 = if (obj.get("lyrics")) |v| switch (v) {
        .string => |s| s,
        else => return error.InvalidLyricsChars,
    } else "[Instrumental]";

    const dur = try parseJsonDuration(obj);
    const steps = try parseJsonSteps(obj);
    const seed = try parseJsonSeed(obj);
    const creat_i = try parseJsonCreativity(obj);

    const samp_s: []const u8 = if (obj.get("sampler")) |v| switch (v) {
        .string => |s| s,
        else => return error.InvalidSampler,
    } else "ab3";

    var bpm_buf: [16]u8 = undefined;
    const bpm_s: []const u8 = if (obj.get("bpm")) |v| switch (v) {
        .string => |s| s,
        .integer => |i| blk: {
            if (i < 40 or i > 240) return error.InvalidBpm;
            break :blk std.fmt.bufPrint(&bpm_buf, "{d}", .{i}) catch return error.InvalidBpm;
        },
        else => return error.InvalidBpm,
    } else "auto";

    const key_s: []const u8 = if (obj.get("keyscale")) |v| switch (v) {
        .string => |s| s,
        else => return error.InvalidKeyscale,
    } else "auto";

    const ts_s: []const u8 = if (obj.get("timesignature")) |v| switch (v) {
        .string => |s| s,
        else => return error.InvalidTimeSignature,
    } else "auto";

    const lang_s: []const u8 = if (obj.get("language")) |v| switch (v) {
        .string => |s| s,
        else => return error.InvalidLanguage,
    } else "auto";

    const valid = try validateMusicParams(
        cap_v.string,
        raw_lyr,
        inst,
        dur,
        steps,
        seed,
        samp_s,
        bpm_s,
        key_s,
        ts_s,
        lang_s,
        creat_i,
    );

    const cap_dup = try a.dupe(u8, valid.caption);
    errdefer a.free(cap_dup);
    const lyr_dup = try a.dupe(u8, valid.lyrics);
    errdefer a.free(lyr_dup);
    const bpm_dup = try a.dupe(u8, valid.bpm);
    errdefer a.free(bpm_dup);
    const key_dup = try a.dupe(u8, valid.keyscale);
    errdefer a.free(key_dup);
    const ts_dup = try a.dupe(u8, valid.timesignature);
    errdefer a.free(ts_dup);
    const lang_dup = try a.dupe(u8, valid.language);
    errdefer a.free(lang_dup);

    return .{
        .cap = cap_dup,
        .lyr = lyr_dup,
        .bpm_ov = bpm_dup,
        .key_ov = key_dup,
        .ts_ov = ts_dup,
        .lang_ov = lang_dup,
        .instrumental = valid.instrumental,
        .dur = valid.duration,
        .samp = valid.sampler,
        .steps = valid.steps,
        .seed = valid.seed,
        .creativity = valid.creativity,
    };
}

pub fn buildGenerateErrorJson(a: std.mem.Allocator, msg: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"error\":");
    try appendJsonStr(a, &out, msg);
    try out.appendSlice(a, ",\"started\":false}");
    return out.toOwnedSlice(a);
}

pub fn buildModelsJson() []const u8 {
    return "{\"object\":\"list\",\"data\":[{\"id\":\"trihelix-music\",\"object\":\"model\",\"owned_by\":\"trihelix\",\"trihelix\":{\"engine\":\"xdna2-npu+vulkan-igpu\",\"capabilities\":[\"music\",\"audio\"],\"recommended_role\":\"music-studio\"}}]}";
}

pub fn buildNotFoundJson(a: std.mem.Allocator, bound_port: u16) ![]u8 {
    var msg_buf: [160]u8 = undefined;
    const msg = std.fmt.bufPrint(&msg_buf, "This server is Music Studio. Use POST /api/generate or open http://127.0.0.1:{d}/", .{bound_port}) catch "This server is Music Studio. Use POST /api/generate.";
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"error\":{\"message\":");
    try appendJsonStr(a, &out, msg);
    try out.appendSlice(a, ",\"type\":\"invalid_request_error\"}}");
    return out.toOwnedSlice(a);
}

pub fn buildStatusJson(a: std.mem.Allocator, state: *MusicJobState) ![]u8 {
    var det_copy: [128]u8 = undefined;
    var plan_copy: [2048]u8 = undefined;
    var ts_copy: [16]u8 = undefined;
    var lang_copy: [16]u8 = undefined;
    var samp_copy: [16]u8 = undefined;

    state.lock();
    const st_s = state.status;
    const pct = state.stage_pct;
    const det_len = state.stage_detail_len;
    @memcpy(det_copy[0..det_len], state.stage_detail[0..det_len]);
    const blm = state.backend_lm;
    const bdit = state.backend_dit;
    const bvae = state.backend_vae;
    const lms = state.load_ms;
    const mt = state.music_tokens;
    const ut = state.unique_tokens;
    const tps = state.tok_per_s;
    const es = state.elapsed_s;
    const gid = state.generation_id;
    const plen = state.plan_len;
    @memcpy(plan_copy[0..plen], state.plan_text[0..plen]);
    const ts_len = state.active_timesignature_len;
    @memcpy(ts_copy[0..ts_len], state.active_timesignature[0..ts_len]);
    const lang_len = state.active_language_len;
    @memcpy(lang_copy[0..lang_len], state.active_language[0..lang_len]);
    const samp_len = state.active_sampler_len;
    @memcpy(samp_copy[0..samp_len], state.active_sampler[0..samp_len]);
    const seed = state.active_seed;
    const creativity = state.active_creativity;
    state.unlock();

    const ts_s = if (ts_len > 0) ts_copy[0..ts_len] else "auto";
    const lang_s = if (lang_len > 0) lang_copy[0..lang_len] else "auto";
    const samp_s = if (samp_len > 0) samp_copy[0..samp_len] else "ab3";

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "{\"status\":");
    try appendJsonStr(a, &out, st_s);
    var nbuf: [256]u8 = undefined;
    try out.appendSlice(a, std.fmt.bufPrint(&nbuf, ",\"stage_pct\":{d},\"stage_detail\":", .{pct}) catch unreachable);
    try appendJsonStr(a, &out, det_copy[0..det_len]);
    try out.appendSlice(a, ",\"backend_lm\":");
    try appendJsonStr(a, &out, blm);
    try out.appendSlice(a, ",\"backend_dit\":");
    try appendJsonStr(a, &out, bdit);
    try out.appendSlice(a, ",\"backend_vae\":");
    try appendJsonStr(a, &out, bvae);
    try out.appendSlice(a, std.fmt.bufPrint(&nbuf, ",\"load_ms\":{d},\"music_tokens\":{d},\"unique_tokens\":{d},\"tok_per_s\":{d:.2},\"elapsed_s\":{d:.2},\"generation_id\":{d},\"plan\":", .{
        lms, mt, ut, tps, es, gid,
    }) catch unreachable);
    try appendJsonStr(a, &out, plan_copy[0..plen]);
    try out.appendSlice(a, ",\"timesignature\":");
    try appendJsonStr(a, &out, ts_s);
    try out.appendSlice(a, ",\"language\":");
    try appendJsonStr(a, &out, lang_s);
    try out.appendSlice(a, ",\"sampler\":");
    try appendJsonStr(a, &out, samp_s);
    try out.appendSlice(a, std.fmt.bufPrint(&nbuf, ",\"seed\":{d},\"creativity\":{d}}}", .{ seed, creativity }) catch unreachable);
    return out.toOwnedSlice(a);
}

pub fn buildHistoryJson(a: std.mem.Allocator, state: *MusicJobState) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '[');

    state.lock();
    defer state.unlock();

    for (0..state.n_takes) |ti| {
        const tk = &state.takes[ti];
        if (ti > 0) try out.append(a, ',');
        var nbuf: [192]u8 = undefined;
        try out.appendSlice(a, std.fmt.bufPrint(&nbuf, "{{\"id\":{d},\"caption\":", .{tk.id}) catch unreachable);
        try appendJsonStr(a, &out, tk.caption[0..tk.caption_len]);
        try out.appendSlice(a, ",\"bpm\":");
        try appendJsonStr(a, &out, tk.bpm[0..tk.bpm_len]);
        try out.appendSlice(a, ",\"key\":");
        try appendJsonStr(a, &out, tk.key[0..tk.key_len]);
        try out.appendSlice(a, ",\"timesignature\":");
        try appendJsonStr(a, &out, if (tk.timesignature_len > 0) tk.timesignature[0..tk.timesignature_len] else "auto");
        try out.appendSlice(a, ",\"language\":");
        try appendJsonStr(a, &out, if (tk.language_len > 0) tk.language[0..tk.language_len] else "auto");
        try out.appendSlice(a, ",\"sampler\":");
        try appendJsonStr(a, &out, if (tk.sampler_len > 0) tk.sampler[0..tk.sampler_len] else "ab3");
        try out.appendSlice(a, std.fmt.bufPrint(&nbuf, ",\"seed\":{d},\"creativity\":{d},\"duration\":{d},\"tokens\":{d},\"elapsed_s\":{d:.2}}}", .{
            tk.seed,
            tk.creativity,
            tk.duration,
            tk.tokens,
            tk.elapsed_s,
        }) catch unreachable);
    }
    try out.append(a, ']');
    return out.toOwnedSlice(a);
}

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

fn sendHttpWithStatus(cli: ws.SOCKET, status_line: []const u8, content_type: []const u8, body: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{ status_line, content_type, body.len }) catch return;
    sendAll(cli, hdr);
    if (body.len > 0) sendAll(cli, body);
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
    const actual_port = ws.boundPort(srv, port);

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
    state.setActiveParams("auto", "auto", "ab3", 2026, 60);
    const ready_msg = "Ready (warm-loaded · 0 ms reload)";
    state.stage_detail_len = copyUtf8Truncated(&state.stage_detail, ready_msg);

    std.debug.print("TriHelix Music Studio listening on http://127.0.0.1:{d}/ (loaded in {d} ms | Powered by ACE Music https://acemusic.ai)\n", .{ actual_port, boot_ms });
    var req_buf: [65536]u8 = undefined;

    while (true) {
        const cli = ws.accept(srv, null, null);
        if (cli == ws.INVALID_SOCKET) continue;
        defer _ = ws.closesocket(cli);

        const req = recvFullHttpReq(cli, &req_buf) orelse continue;

        if (std.mem.startsWith(u8, req, "GET / ") or std.mem.startsWith(u8, req, "GET /index.html")) {
            sendHttpWithStatus(cli, "200 OK", "text/html; charset=utf-8", STUDIO_HTML);
        } else if (std.mem.startsWith(u8, req, "GET /health")) {
            sendHttpWithStatus(cli, "200 OK", "application/json", "{\"status\":\"ok\",\"engine\":\"trihelix-music\"}");
        } else if (std.mem.startsWith(u8, req, "GET /api/status")) {
            const body = buildStatusJson(a, &state) catch {
                sendHttpWithStatus(cli, "500 Internal Server Error", "application/json", "{\"error\":\"internal_error\"}");
                continue;
            };
            defer a.free(body);
            sendHttpWithStatus(cli, "200 OK", "application/json", body);
        } else if (std.mem.startsWith(u8, req, "GET /v1/models") or std.mem.startsWith(u8, req, "GET /models ")) {
            sendHttpWithStatus(cli, "200 OK", "application/json", buildModelsJson());
        } else if (std.mem.startsWith(u8, req, "GET /api/history")) {
            const body = buildHistoryJson(a, &state) catch {
                sendHttpWithStatus(cli, "500 Internal Server Error", "application/json", "{\"error\":\"internal_error\"}");
                continue;
            };
            defer a.free(body);
            sendHttpWithStatus(cli, "200 OK", "application/json", body);
        } else if (std.mem.startsWith(u8, req, "POST /api/generate")) {
            if (state.busy.cmpxchgStrong(0, 1, .acquire, .monotonic) != null) {
                sendHttpWithStatus(cli, "409 Conflict", "application/json", "{\"error\":\"generation_in_progress\",\"started\":false}");
                continue;
            }
            const body_off = std.mem.indexOf(u8, req, "\r\n\r\n") orelse {
                state.busy.store(0, .release);
                sendHttpWithStatus(cli, "400 Bad Request", "application/json", "{\"error\":\"Malformed HTTP request\",\"started\":false}");
                continue;
            };
            const jbody = req[body_off + 4 ..];
            const payload = parseGenerateJson(a, jbody) catch |err| {
                state.busy.store(0, .release);
                const msg = switch (err) {
                    error.OutOfMemory => {
                        sendHttpWithStatus(cli, "500 Internal Server Error", "application/json", "{\"error\":\"internal_error\",\"started\":false}");
                        continue;
                    },
                    else => |ve| validationErrorMessage(@errorCast(ve)),
                };
                const err_json = buildGenerateErrorJson(a, msg) catch "{\"error\":\"invalid_request\",\"started\":false}";
                defer if (err_json.ptr != ("{\"error\":\"invalid_request\",\"started\":false}").ptr) a.free(err_json);
                sendHttpWithStatus(cli, "400 Bad Request", "application/json", err_json);
                continue;
            };

            const JobCtx = struct {
                a: std.mem.Allocator,
                eng: *StudioEngines,
                cap: []u8,
                lyr: []u8,
                bpm_ov: []u8,
                key_ov: []u8,
                ts_ov: []u8,
                lang_ov: []u8,
                dur: usize,
                samp: adit.Sampler,
                steps: usize,
                seed: u64,
                creativity: u8,
                st: *MusicJobState,
                fn run(c: *@This()) void {
                    defer c.st.busy.store(0, .release);
                    defer c.a.free(c.cap);
                    defer c.a.free(c.lyr);
                    defer c.a.free(c.bpm_ov);
                    defer c.a.free(c.key_ov);
                    defer c.a.free(c.ts_ov);
                    defer c.a.free(c.lang_ov);
                    defer c.a.destroy(c);
                    c.st.lock();
                    const next_id = c.st.generation_id + 1;
                    c.st.unlock();
                    var pbuf: [128]u8 = undefined;
                    const out_p = std.fmt.bufPrint(&pbuf, "trihelix_takes/take_{d}_{d}.wav", .{ next_id, c.seed }) catch "trihelix_takes/take_latest.wav";
                    runMusicWithEngines(
                        c.a,
                        c.eng,
                        out_p,
                        c.cap,
                        c.lyr,
                        c.dur,
                        c.samp,
                        c.steps,
                        c.seed,
                        .{
                            .bpm = c.bpm_ov,
                            .keyscale = c.key_ov,
                            .timesignature = c.ts_ov,
                            .language = c.lang_ov,
                            .creativity = c.creativity,
                        },
                        c.st,
                    ) catch {
                        c.st.setProgress("error", 0, "Generation failed");
                    };
                }
            };
            const jc = a.create(JobCtx) catch {
                payload.deinit(a);
                state.busy.store(0, .release);
                sendHttpWithStatus(cli, "500 Internal Server Error", "application/json", "{\"error\":\"internal_error\",\"started\":false}");
                continue;
            };
            jc.* = .{
                .a = a,
                .eng = &eng,
                .cap = payload.cap,
                .lyr = payload.lyr,
                .bpm_ov = payload.bpm_ov,
                .key_ov = payload.key_ov,
                .ts_ov = payload.ts_ov,
                .lang_ov = payload.lang_ov,
                .dur = payload.dur,
                .samp = payload.samp,
                .steps = payload.steps,
                .seed = payload.seed,
                .creativity = payload.creativity,
                .st = &state,
            };
            state.setActiveParams(payload.ts_ov, payload.lang_ov, samplerName(payload.samp), payload.seed, payload.creativity);
            const th = std.Thread.spawn(.{}, JobCtx.run, .{jc}) catch {
                payload.deinit(a);
                a.destroy(jc);
                state.busy.store(0, .release);
                sendHttpWithStatus(cli, "500 Internal Server Error", "application/json", "{\"error\":\"internal_error\",\"started\":false}");
                continue;
            };
            th.detach();
            sendHttpWithStatus(cli, "200 OK", "application/json", "{\"started\":true}");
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
                    sendHttpWithStatus(cli, "200 OK", "audio/wav", wav_bytes);
                } else |_| {
                    sendAll(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            } else {
                sendAll(cli, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        } else {
            const nf_json = buildNotFoundJson(a, actual_port) catch {
                sendHttpWithStatus(cli, "404 Not Found", "application/json", "{\"error\":{\"message\":\"This server is Music Studio.\",\"type\":\"invalid_request_error\"}}");
                continue;
            };
            defer a.free(nf_json);
            sendHttpWithStatus(cli, "404 Not Found", "application/json", nf_json);
        }
    }
}

test "creativity=60 matches baseline temp=1.00 and top_p=0.95" {
    const s60 = creativityToSampling(60);
    try std.testing.expectApproxEqAbs(@as(f32, 1.00), s60.stage2_temp, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), s60.stage2_top_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.00), s60.stage1_temp, 1e-6);

    const s0 = creativityToSampling(0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.55), s0.stage2_temp, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.89), s0.stage2_top_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), s0.stage1_temp, 1e-6);

    const s100 = creativityToSampling(100);
    try std.testing.expectApproxEqAbs(@as(f32, 1.30), s100.stage2_temp, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.99), s100.stage2_top_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.15), s100.stage1_temp, 1e-6);
}

test "PlanFields rewrite overrides existing keys, inserts missing keys before </think>, and strips injection" {
    const a = std.testing.allocator;
    const raw =
        \\<think>
        \\bpm: 118
        \\caption: Sunny synth pop
        \\duration: 20
        \\</think>
        \\trailing junk ignored
    ;
    const rw = try rewritePlan(a, raw, 45, "128\nmalicious: true", "A# minor", "3/4", "fi");
    defer a.free(rw);

    const pf = parsePlanFields(rw);
    try std.testing.expectEqualStrings("45", pf.duration);
    try std.testing.expectEqualStrings("128malicious true", pf.bpm);
    try std.testing.expectEqualStrings("A# minor", pf.keyscale);
    try std.testing.expectEqualStrings("3/4", pf.timesignature);
    try std.testing.expectEqualStrings("fi", pf.language);
    try std.testing.expect(std.mem.endsWith(u8, rw, "\n</think>"));
    try std.testing.expect(std.mem.indexOf(u8, rw, "malicious: true") == null);
    try std.testing.expect(std.mem.indexOf(u8, rw, "trailing junk") == null);
}

test "resolveVocalLanguage handles instrumental, explicit override, and ASCII vs non-ASCII fallback" {
    try std.testing.expectEqualStrings("zxx", resolveVocalLanguage("en", "en", "Rock", "[Instrumental]", true));
    try std.testing.expectEqualStrings("fi", resolveVocalLanguage("fi", "en", "Rock", "Hei maailma", false));
    try std.testing.expectEqualStrings("en", resolveVocalLanguage("auto", "N/A", "Indie rock", "Running down the highway", false));
    try std.testing.expectEqualStrings("und", resolveVocalLanguage("auto", "unknown", "Finnish rock", "Pohjolan yössä tuuli soi", false));
    try std.testing.expectEqualStrings("es", resolveVocalLanguage("auto", "es", "Latin pop", "Hola", false));
}

test "appendJsonStr and UTF-8-safe truncation produce valid JSON and valid UTF-8" {
    const a = std.testing.allocator;
    // "ä" is 2 bytes (0xC3 0xA4). Splitting at byte 4 in "abcä" must back up to 3 ("abc").
    try std.testing.expectEqualStrings("abc", truncateUtf8Safe("abcä", 4));
    try std.testing.expectEqualStrings("abcä", truncateUtf8Safe("abcä", 5));

    var st = MusicJobState{};
    const long_ae = "ääääääääääääääääääääääääääääääääääääääääääääääääääääääääääääääääääääää";
    const long_oe = "öööööööööööööööööööööööööööööööööööööööööööööööööööööööööööööööööööööö";
    st.setProgress("dit", 50, "He said \"hi\"\nline2\\tab\t" ++ long_ae);
    st.setPlan("<think>\ncaption: \"Test\"\n</think>");
    st.lock();
    st.generation_id = 1;
    st.recordTakeLocked("Quote \"test\"\nLine2 " ++ long_oe, "120", "C# minor", "6/8", "fi", "euler", 777, 80, 30, 750, 4.25, "trihelix_takes/take_1_777.wav");
    st.unlock();

    const st_json = try buildStatusJson(a, &st);
    defer a.free(st_json);
    var p_st = try std.json.parseFromSlice(std.json.Value, a, st_json, .{});
    defer p_st.deinit();
    try std.testing.expect(std.unicode.utf8ValidateSlice(p_st.value.object.get("stage_detail").?.string));
    try std.testing.expectEqualStrings("<think>\ncaption: \"Test\"\n</think>", p_st.value.object.get("plan").?.string);

    const hist_json = try buildHistoryJson(a, &st);
    defer a.free(hist_json);
    var p_hist = try std.json.parseFromSlice(std.json.Value, a, hist_json, .{});
    defer p_hist.deinit();
    const item = p_hist.value.array.items[0].object;
    try std.testing.expect(std.unicode.utf8ValidateSlice(item.get("caption").?.string));
    try std.testing.expectEqualStrings("6/8", item.get("timesignature").?.string);
    try std.testing.expectEqualStrings("fi", item.get("language").?.string);
    try std.testing.expectEqualStrings("euler", item.get("sampler").?.string);
    try std.testing.expectEqual(@as(i64, 777), item.get("seed").?.integer);
    try std.testing.expectEqual(@as(i64, 80), item.get("creativity").?.integer);
}

test "TakeRecord ring-shifts cleanly at 64 entries" {
    var st = MusicJobState{};
    st.lock();
    for (1..66) |i| {
        st.generation_id = i;
        st.recordTakeLocked("Cap", "120", "C major", "4/4", "en", "ab3", @intCast(i), 60, 20, 500, 1.5, "trihelix_takes/t.wav");
    }
    st.unlock();
    try std.testing.expectEqual(@as(usize, 64), st.n_takes);
    try std.testing.expectEqual(@as(u64, 2), st.takes[0].id);
    try std.testing.expectEqual(@as(u64, 65), st.takes[63].id);
}

test "parseGenerateJson enforces bounds, allowlists, instrumental invariant, and busy guard" {
    const a = std.testing.allocator;

    // Valid request with creativity & new fields
    var ok_p = try parseGenerateJson(a, "{\"caption\":\"Synthwave\",\"lyrics\":\"[Verse]\\nHello\",\"instrumental\":false,\"duration\":120,\"steps\":20,\"seed\":42,\"sampler\":\"euler\",\"bpm\":\"128\",\"keyscale\":\"F# minor\",\"timesignature\":\"7/8\",\"language\":\"fi\",\"creativity\":75}");
    defer ok_p.deinit(a);
    try std.testing.expectEqual(@as(usize, 120), ok_p.dur);
    try std.testing.expectEqual(adit.Sampler.euler, ok_p.samp);
    try std.testing.expectEqual(@as(u64, 42), ok_p.seed);
    try std.testing.expectEqual(@as(u8, 75), ok_p.creativity);
    try std.testing.expectEqualStrings("7/8", ok_p.ts_ov);
    try std.testing.expectEqualStrings("fi", ok_p.lang_ov);

    // Instrumental forces lyrics=[Instrumental] and language=zxx
    var inst_p = try parseGenerateJson(a, "{\"caption\":\"Ambient\",\"lyrics\":\"ignored\",\"instrumental\":true,\"language\":\"en\"}");
    defer inst_p.deinit(a);
    try std.testing.expectEqualStrings("[Instrumental]", inst_p.lyr);
    try std.testing.expectEqualStrings("zxx", inst_p.lang_ov);

    // Validation rejections -> 400 errors
    try std.testing.expectError(error.InvalidJson, parseGenerateJson(a, "not json"));
    try std.testing.expectError(error.InvalidJson, parseGenerateJson(a, "[1,2,3]"));
    try std.testing.expectError(error.EmptyCaption, parseGenerateJson(a, "{\"caption\":\"   \"}"));
    try std.testing.expectError(error.InvalidDuration, parseGenerateJson(a, "{\"caption\":\"ok\",\"duration\":0}"));
    try std.testing.expectError(error.InvalidDuration, parseGenerateJson(a, "{\"caption\":\"ok\",\"duration\":241}"));
    try std.testing.expectError(error.InvalidSteps, parseGenerateJson(a, "{\"caption\":\"ok\",\"steps\":3}"));
    try std.testing.expectError(error.InvalidSeed, parseGenerateJson(a, "{\"caption\":\"ok\",\"seed\":0}"));
    try std.testing.expectError(error.InvalidSeed, parseGenerateJson(a, "{\"caption\":\"ok\",\"seed\":-5}"));
    try std.testing.expectError(error.InvalidSampler, parseGenerateJson(a, "{\"caption\":\"ok\",\"sampler\":\"rk4\"}"));
    try std.testing.expectError(error.InvalidTimeSignature, parseGenerateJson(a, "{\"caption\":\"ok\",\"timesignature\":\"9/8\"}"));
    try std.testing.expectError(error.InvalidLanguage, parseGenerateJson(a, "{\"caption\":\"ok\",\"language\":\"klingon\"}"));
    try std.testing.expectError(error.InvalidBpm, parseGenerateJson(a, "{\"caption\":\"ok\",\"bpm\":\"300\"}"));
    try std.testing.expectError(error.InvalidBpm, parseGenerateJson(a, "{\"caption\":\"ok\",\"bpm\":\"120\\nfake:1\"}"));
    try std.testing.expectError(error.InvalidKeyscale, parseGenerateJson(a, "{\"caption\":\"ok\",\"keyscale\":\"C:evil\"}"));
    try std.testing.expectError(error.InvalidCreativity, parseGenerateJson(a, "{\"caption\":\"ok\",\"creativity\":105}"));
    try std.testing.expectError(error.VocalLyricsWithInstrumentalLang, parseGenerateJson(a, "{\"caption\":\"ok\",\"lyrics\":\"Sing along\",\"instrumental\":false,\"language\":\"zxx\"}"));

    // Models & 404 JSON
    try std.testing.expect(std.mem.indexOf(u8, buildModelsJson(), "\"trihelix-music\"") != null);
    const nf = try buildNotFoundJson(a, 9999);
    defer a.free(nf);
    try std.testing.expect(std.mem.indexOf(u8, nf, "http://127.0.0.1:9999/") != null);

    // Busy guard atomic contract
    var st = MusicJobState{};
    try std.testing.expect(st.busy.cmpxchgStrong(0, 1, .acquire, .monotonic) == null);
    try std.testing.expect(st.busy.cmpxchgStrong(0, 1, .acquire, .monotonic) != null);
    st.busy.store(0, .release);
}

test "recordTakeLocked normalizes N/A, unknown, and und to auto for safe replay" {
    const a = std.testing.allocator;
    var st = MusicJobState{};
    st.lock();
    st.generation_id = 1;
    st.recordTakeLocked("Nordic Song", "N/A", "unknown", "N/A", "und", "ab3", 42, 0, 20, 500, 3.2, "trihelix_takes/take_1_42.wav");
    st.unlock();

    const hist = try buildHistoryJson(a, &st);
    defer a.free(hist);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, hist, .{});
    defer parsed.deinit();
    const item = parsed.value.array.items[0].object;
    try std.testing.expectEqualStrings("auto", item.get("bpm").?.string);
    try std.testing.expectEqualStrings("auto", item.get("key").?.string);
    try std.testing.expectEqualStrings("auto", item.get("timesignature").?.string);
    try std.testing.expectEqualStrings("auto", item.get("language").?.string);
    try std.testing.expectEqual(@as(i64, 0), item.get("creativity").?.integer);
}
