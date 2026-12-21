//! Reusable, model-agnostic token sampling & lossless speculative drafting for `trihelix`:
//!   - `SamplingParams` + `TopK32`: stack-allocated top-32 candidate tracking (`temperature`, `top_p`, `min_p`, `repeat_penalty`)
//!   - `Dist32`: exact Leviathan/Chen speculative rejection sampling (`min(1, P/Q)`) + residual resampling (`norm(max(0, P - Q))`)
//!   - `SuffixIndex`: O(1) 3-gram hash matcher over prompt + generation history for zero-cost verbatim draft bursts

const std = @import("std");

pub const MAX_DRAFT_B: usize = 8;
pub const TOP_CANDS: usize = 32;

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    min_p: f32 = 0.0,
    repeat_penalty: f32 = 1.0,
    repeat_last_n: usize = 128,
    /// Per-request switch: disable all speculation (MTP, DFlash2, suffix, n-gram).
    no_drafts: bool = false,

    pub inline fn isPureGreedy(self: SamplingParams) bool {
        return self.temperature <= 0.01 and self.repeat_penalty <= 1.001;
    }
};

pub const TopK32 = struct {
    vals: [TOP_CANDS]f32 = @splat(-std.math.inf(f32)),
    ids: [TOP_CANDS]u32 = @splat(0),
    min_val: f32 = -std.math.inf(f32),
    min_idx: usize = 0,

    pub inline fn push(self: *TopK32, v: f32, id: u32) void {
        if (v <= self.min_val) return;
        self.vals[self.min_idx] = v;
        self.ids[self.min_idx] = id;
        var mv = self.vals[0];
        var mi: usize = 0;
        for (1..TOP_CANDS) |i| {
            if (self.vals[i] < mv) {
                mv = self.vals[i];
                mi = i;
            }
        }
        self.min_val = mv;
        self.min_idx = mi;
    }

    pub fn mergeFrom(self: *TopK32, other: *const TopK32) void {
        for (0..TOP_CANDS) |i| {
            if (other.vals[i] > self.min_val) self.push(other.vals[i], other.ids[i]);
        }
    }
};

/// Stack-allocated normalized top-32 probability distribution for `min_p`/`top_p` sampling
/// and mathematically exact Leviathan/Chen speculative rejection + residual resampling.
pub const Dist32 = struct {
    ids: [TOP_CANDS]u32 = @splat(0),
    probs: [TOP_CANDS]f32 = @splat(0.0),
    len: usize = 0,

    pub fn fromDeterministic(tok: u32) Dist32 {
        var d = Dist32{};
        d.ids[0] = tok;
        d.probs[0] = 1.0;
        d.len = 1;
        return d;
    }

    pub fn buildFromTopK(top_in: *const TopK32, recent: []const u32, sp: SamplingParams) Dist32 {
        var vals = top_in.vals;
        const ids = top_in.ids;

        // 1. Apply llama.cpp-style repetition penalty over recent window
        if (sp.repeat_penalty > 1.001 and recent.len > 0) {
            const win_start = if (recent.len > sp.repeat_last_n) recent.len - sp.repeat_last_n else 0;
            const rwin = recent[win_start..];
            for (0..TOP_CANDS) |i| {
                if (vals[i] == -std.math.inf(f32)) continue;
                const cid = ids[i];
                var seen = false;
                for (rwin) |rt| {
                    if (rt == cid) {
                        seen = true;
                        break;
                    }
                }
                if (seen) {
                    vals[i] = if (vals[i] > 0.0) vals[i] / sp.repeat_penalty else vals[i] * sp.repeat_penalty;
                }
            }
        }

        // 2. Sort top candidates descending by penalized logit
        var order: [TOP_CANDS]usize = undefined;
        for (0..TOP_CANDS) |i| order[i] = i;
        for (0..TOP_CANDS) |i| {
            var best = i;
            for (i + 1..TOP_CANDS) |j| {
                if (vals[order[j]] > vals[order[best]]) best = j;
            }
            const tmp = order[i];
            order[i] = order[best];
            order[best] = tmp;
        }

        if (sp.temperature <= 0.01) {
            return fromDeterministic(ids[order[0]]);
        }

        // 3. Temperature softmax + min_p + top_p truncation + renormalization
        const max_v = vals[order[0]];
        if (!std.math.isFinite(max_v)) return fromDeterministic(ids[order[0]]);
        const inv_t: f32 = 1.0 / @max(sp.temperature, 0.01);
        var d = Dist32{};
        var sum_p: f32 = 0.0;
        var n_valid: usize = 0;
        for (0..TOP_CANDS) |k| {
            const v = vals[order[k]];
            if (!std.math.isFinite(v)) break;
            const p = @exp((v - max_v) * inv_t);
            d.ids[n_valid] = ids[order[k]];
            d.probs[n_valid] = p;
            sum_p += p;
            n_valid += 1;
        }
        if (n_valid == 0 or sum_p <= 0.0) return fromDeterministic(ids[order[0]]);

        if (sp.min_p > 0.0) {
            var keep: usize = 1;
            while (keep < n_valid and d.probs[keep] >= sp.min_p) : (keep += 1) {}
            n_valid = keep;
            sum_p = 0.0;
            for (0..n_valid) |k| sum_p += d.probs[k];
        }

        const inv_sum = 1.0 / sum_p;
        var cum: f32 = 0.0;
        var cut: usize = n_valid;
        const tp = std.math.clamp(sp.top_p, 0.05, 1.0);
        for (0..n_valid) |k| {
            d.probs[k] *= inv_sum;
            cum += d.probs[k];
            if (cum >= tp) {
                cut = k + 1;
                break;
            }
        }
        d.len = @max(@as(usize, 1), cut);
        if (cum > 0.0) {
            const renorm = 1.0 / cum;
            for (0..d.len) |k| d.probs[k] *= renorm;
        }
        return d;
    }

    pub fn probOf(self: *const Dist32, tok: u32) f32 {
        for (0..self.len) |i| {
            if (self.ids[i] == tok) return self.probs[i];
        }
        return 0.0;
    }

    pub fn sample(self: *const Dist32, rng: std.Random) u32 {
        if (self.len <= 1) return self.ids[0];
        const r = rng.float(f32);
        var acc: f32 = 0.0;
        for (0..self.len) |i| {
            acc += self.probs[i];
            if (r < acc) return self.ids[i];
        }
        return self.ids[self.len - 1];
    }

    /// Exact Leviathan/Chen residual resampling on rejection: norm(max(0, P(v) - Q(v))).
    pub fn sampleResidual(target: *const Dist32, draft: *const Dist32, rng: std.Random) u32 {
        var total_res: f32 = 0.0;
        for (0..target.len) |i| {
            const diff = target.probs[i] - draft.probOf(target.ids[i]);
            if (diff > 0.0) total_res += diff;
        }
        if (total_res <= 1e-12) return target.sample(rng);
        const thresh = rng.float(f32) * total_res;
        var acc: f32 = 0.0;
        var last_id: u32 = target.ids[0];
        for (0..target.len) |i| {
            const diff = target.probs[i] - draft.probOf(target.ids[i]);
            if (diff > 0.0) {
                last_id = target.ids[i];
                acc += diff;
                if (thresh < acc) return target.ids[i];
            }
        }
        return last_id;
    }
};

pub fn sampleTopK32(
    top: *TopK32,
    recent: []const u32,
    sp: SamplingParams,
    rng: std.Random,
) u32 {
    const d = Dist32.buildFromTopK(top, recent, sp);
    return d.sample(rng);
}

pub const SuffixProposal = struct {
    tokens: [MAX_DRAFT_B]u32 = @splat(0),
    len: usize = 0,
    match_len: usize = 0,
};

/// Fast O(1) 3-gram hash index over prompt + generated history (< 2 us/round, zero extra weights).
/// Proposes up to `MAX_DRAFT_B - 1` lossless draft tokens on repeated code/HTML/JSON/identifier spans.
pub const SuffixIndex = struct {
    const num_buckets = 16384;
    const bucket_cap = 8;

    const Bucket = struct {
        pos: [bucket_cap]u32 = @splat(0),
        count: u8 = 0,
        head: u8 = 0,
    };

    a: std.mem.Allocator,
    history: std.ArrayList(u32) = .empty,
    buckets: []Bucket,

    pub fn init(a: std.mem.Allocator) !SuffixIndex {
        const buckets = try a.alloc(Bucket, num_buckets);
        for (buckets) |*b| b.* = .{};
        return .{ .a = a, .buckets = buckets };
    }

    pub fn deinit(self: *SuffixIndex) void {
        self.history.deinit(self.a);
        self.a.free(self.buckets);
    }

    pub fn reset(self: *SuffixIndex) void {
        self.history.clearRetainingCapacity();
        for (self.buckets) |*b| b.* = .{};
    }

    inline fn hash3(t0: u32, t1: u32, t2: u32) usize {
        var h: u64 = t0;
        h = (h *% 0x9E3779B97F4A7C15) ^ t1;
        h = (h *% 0xBF58476D1CE4E5B9) ^ t2;
        h ^= h >> 30;
        return @intCast(h & (num_buckets - 1));
    }

    pub fn append(self: *SuffixIndex, tok: u32) !void {
        const idx: u32 = @intCast(self.history.items.len);
        try self.history.append(self.a, tok);
        if (idx >= 2) {
            const h = hash3(self.history.items[idx - 2], self.history.items[idx - 1], tok);
            var b = &self.buckets[h];
            b.pos[b.head] = idx;
            b.head = (b.head + 1) % bucket_cap;
            if (b.count < bucket_cap) b.count += 1;
        }
    }

    pub fn appendSlice(self: *SuffixIndex, toks: []const u32) !void {
        try self.history.ensureUnusedCapacity(self.a, toks.len);
        for (toks) |t| try self.append(t);
    }

    pub fn propose(self: *const SuffixIndex, pending: u32, max_drafts: usize) SuffixProposal {
        var prop = SuffixProposal{};
        const h = self.history.items;
        if (h.len < 3 or max_drafts == 0) return prop;

        const t0 = h[h.len - 2];
        const t1 = h[h.len - 1];
        const t2 = pending;
        const b = &self.buckets[hash3(t0, t1, t2)];
        if (b.count == 0) return prop;

        var best_match: usize = 0;
        var best_end: usize = 0;
        var best_avail: usize = 0;

        for (0..b.count) |i| {
            const end_idx: usize = b.pos[i];
            if (end_idx + 1 >= h.len or end_idx < 2) continue;
            if (h[end_idx] != t2 or h[end_idx - 1] != t1 or h[end_idx - 2] != t0) continue;

            var mlen: usize = 3;
            const max_back = @min(end_idx - 2, h.len - 2);
            while (mlen < 32 and mlen - 3 < max_back) {
                if (h[end_idx - mlen] != h[h.len - mlen]) break;
                mlen += 1;
            }
            const avail = h.len - (end_idx + 1);
            if (mlen > best_match or (mlen == best_match and end_idx > best_end)) {
                best_match = mlen;
                best_end = end_idx;
                best_avail = avail;
            }
        }

        if (best_match < 3 or best_avail == 0) return prop;
        const take = @min(@min(max_drafts, best_avail), MAX_DRAFT_B - 1);
        @memcpy(prop.tokens[0..take], h[best_end + 1 ..][0..take]);
        prop.len = take;
        prop.match_len = best_match;
        return prop;
    }
};

/// Rolling 32-round speculative acceptance tracker (`SPEC_ADAPT`, `W=32, floor=0.35, R=64`):
/// pauses neural drafting for `cooldown_tokens` (`64`) when rolling acceptance drops `< 35%`
/// on high-entropy creative prose, then automatically re-probes with a fresh window.
/// `100%` distribution-preserving (`0.0` change to output logits/tokens!).
pub const SpecAdaptTracker = struct {
    pub const WIN: usize = 32;

    enabled: bool = true,
    floor: f32 = 0.35,
    cooldown_tokens: u16 = 64,
    drafted_ring: [WIN]u8 = @splat(0),
    accepted_ring: [WIN]u8 = @splat(0),
    head: u8 = 0,
    count: u8 = 0,
    cooldown_rem: u16 = 0,
    trips: u32 = 0,

    pub fn reset(self: *SpecAdaptTracker) void {
        self.drafted_ring = @splat(0);
        self.accepted_ring = @splat(0);
        self.head = 0;
        self.count = 0;
        self.cooldown_rem = 0;
        self.trips = 0;
    }

    pub inline fn allowNeuralDraft(self: *const SpecAdaptTracker) bool {
        return !self.enabled or self.cooldown_rem == 0;
    }

    pub inline fn tickCooldown(self: *SpecAdaptTracker, emitted_tokens: usize) void {
        if (self.cooldown_rem == 0 or emitted_tokens == 0) return;
        const dec: u16 = @intCast(@min(emitted_tokens, 65535));
        self.cooldown_rem -|= dec;
    }

    pub fn recordRound(self: *SpecAdaptTracker, drafted: usize, accepted: usize) void {
        if (!self.enabled or drafted == 0) return;
        self.drafted_ring[self.head] = @intCast(@min(drafted, 255));
        self.accepted_ring[self.head] = @intCast(@min(accepted, 255));
        self.head = @intCast((@as(usize, self.head) + 1) % WIN);
        if (self.count < WIN) self.count += 1;
        if (self.count == WIN) {
            var sum_d: u32 = 0;
            var sum_a: u32 = 0;
            for (0..WIN) |i| {
                sum_d += self.drafted_ring[i];
                sum_a += self.accepted_ring[i];
            }
            if (sum_d > 0 and @as(f32, @floatFromInt(sum_a)) < self.floor * @as(f32, @floatFromInt(sum_d))) {
                self.cooldown_rem = self.cooldown_tokens;
                self.count = 0;
                self.head = 0;
                self.trips += 1;
            }
        }
    }
};

test "sampleTopK32 applies repeat_penalty cleanly to break greedy loops" {
    var top = TopK32{};
    top.push(10.0, 42);
    top.push(9.6, 99);
    top.push(1.0, 7);
    var prng = std.Random.DefaultPrng.init(1);
    var top_a = top;
    try std.testing.expectEqual(@as(u32, 42), sampleTopK32(&top_a, &.{42}, .{ .temperature = 0.0, .repeat_penalty = 1.0 }, prng.random()));
    var top_b = top;
    try std.testing.expectEqual(@as(u32, 99), sampleTopK32(&top_b, &.{42}, .{ .temperature = 0.0, .repeat_penalty = 1.10 }, prng.random()));
}

test "SuffixIndex O(1) 3-gram matcher proposes exact lossless continuations" {
    const a = std.testing.allocator;
    var sx = try SuffixIndex.init(a);
    defer sx.deinit();
    try sx.appendSlice(&.{ 10, 20, 30, 40, 50, 60, 70, 10, 20 });
    const prop = sx.propose(30, 3);
    try std.testing.expectEqual(@as(usize, 3), prop.len);
    try std.testing.expectEqual(@as(usize, 3), prop.match_len);
    try std.testing.expectEqualSlices(u32, &.{ 40, 50, 60 }, prop.tokens[0..prop.len]);
    sx.reset();
    try std.testing.expectEqual(@as(usize, 0), sx.propose(30, 3).len);
}

test "Dist32 Leviathan/Chen rejection sampling reproduces exact target distribution" {
    var p = Dist32{ .len = 6 };
    const p_true = [_]f32{ 0.40, 0.25, 0.18, 0.10, 0.05, 0.02 };
    var q = Dist32{ .len = 6 };
    const q_vals = [_]f32{ 0.15, 0.35, 0.25, 0.05, 0.15, 0.05 };
    for (0..6) |i| {
        p.ids[i] = @intCast(i);
        p.probs[i] = p_true[i];
        q.ids[i] = @intCast(i);
        q.probs[i] = q_vals[i];
    }
    var prng = std.Random.DefaultPrng.init(0xC0FFEE123456789);
    const rng = prng.random();
    var counts: [6]usize = @splat(0);
    const trials: usize = 120_000;
    for (0..trials) |_| {
        const x = q.sample(rng);
        const px = p.probOf(x);
        const qx = q.probOf(x);
        const out = if (px >= qx or rng.float(f32) * qx < px) x else Dist32.sampleResidual(&p, &q, rng);
        counts[out] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..6) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(trials));
        tvd += @abs(emp - @as(f64, p_true[i]));
    }
    try std.testing.expect(0.5 * tvd < 0.006);
}

test "Sampled SuffixIndex (Dist32.fromDeterministic + sampleResidual) is 100% distribution-exact" {
    var p = Dist32{ .len = 6 };
    const p_true = [_]f32{ 0.40, 0.25, 0.18, 0.10, 0.05, 0.02 };
    for (0..6) |i| {
        p.ids[i] = @intCast(i);
        p.probs[i] = p_true[i];
    }
    var prng = std.Random.DefaultPrng.init(0x51FF12349876ABCD);
    const rng = prng.random();
    const cands = [_]u32{ 0, 4, 999 }; // high-prob hit, tail hit, and out-of-support miss!
    for (cands) |s_tok| {
        const q = Dist32.fromDeterministic(s_tok);
        var counts: [6]usize = @splat(0);
        const trials: usize = 100_000;
        for (0..trials) |_| {
            const px = p.probOf(s_tok);
            const qx = q.probOf(s_tok); // 1.0
            const out = if (px >= qx or rng.float(f32) * qx < px) s_tok else Dist32.sampleResidual(&p, &q, rng);
            counts[out] += 1;
        }
        var tvd: f64 = 0.0;
        for (0..6) |i| {
            const emp = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(trials));
            tvd += @abs(emp - @as(f64, p_true[i]));
        }
        try std.testing.expect(0.5 * tvd < 0.006);
    }
}

test "SpecAdaptTracker trips 64-token cooldown below 35% acceptance and re-probes cleanly" {
    var tr = SpecAdaptTracker{};
    for (0..31) |_| {
        tr.recordRound(4, 1); // 25% < 35%
        try std.testing.expect(tr.allowNeuralDraft());
    }
    tr.recordRound(4, 1); // 32nd round -> trips!
    try std.testing.expect(!tr.allowNeuralDraft());
    try std.testing.expectEqual(@as(u16, 64), tr.cooldown_rem);
    try std.testing.expectEqual(@as(u32, 1), tr.trips);
    tr.tickCooldown(40);
    try std.testing.expect(!tr.allowNeuralDraft());
    tr.tickCooldown(24);
    try std.testing.expect(tr.allowNeuralDraft());
    for (0..32) |_| tr.recordRound(2, 2); // 100% >= 35%
    try std.testing.expect(tr.allowNeuralDraft());
}
