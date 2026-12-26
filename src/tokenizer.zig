//! Clean-room pure-Zig ByteLevel BPE tokenizer loaded directly from GGUF metadata.
//! Supports Qwen2 / Qwen3 / Qwen4 GPT-2 byte-level BPE (tokens + merges + special tokens).

const std = @import("std");
const gguf = @import("gguf.zig");

fn packPair(a: u32, b: u32) u64 {
    return (@as(u64, a) << 32) | @as(u64, b);
}

pub const SpmMerge = struct {
    rank: u32,
    merged_id: u32,
};

pub const SpmSpecial = struct {
    content: []u8,
    id: u32,
};

pub const Tokenizer = struct {
    a: std.mem.Allocator,
    vocab_size: usize,
    bos_id: u32,
    eos_id: u32,
    im_start_id: ?u32 = null,
    im_end_id: ?u32 = null,
    is_spm: bool = false,
    digit_group_3: bool = false,
    turn_start_id: ?u32 = null,
    turn_end_id: ?u32 = null,
    channel_start_id: ?u32 = null,
    channel_end_id: ?u32 = null,
    tool_open_id: ?u32 = null,
    tool_close_id: ?u32 = null,
    tool_quote_id: ?u32 = null,
    think_id: ?u32 = null,
    id_to_bytes: [][]u8,
    id_to_piece: [][]u8 = &.{},
    piece_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, SpmMerge) = .empty,
    spm_merges: std.AutoHashMapUnmanaged(u64, SpmMerge) = .empty,
    spm_specials: std.ArrayListUnmanaged(SpmSpecial) = .empty,
    byte_to_cp_utf8: [256][2]u8 = undefined,
    byte_to_cp_len: [256]u8 = undefined,
    byte_token_id: [256]u32 = @splat(0),
    cp_to_byte: [512]u8 = @splat(0),
    cp_valid: [512]bool = @splat(false),

    fn initByteTables(self: *Tokenizer) void {
        // GPT-2 bytes_to_unicode mapping
        var direct: [256]bool = @splat(false);
        for (33..127) |b| direct[b] = true;
        for (161..173) |b| direct[b] = true;
        for (174..256) |b| direct[b] = true;

        var next_cp: u21 = 256;
        for (0..256) |b| {
            const cp: u21 = if (direct[b]) @intCast(b) else blk: {
                const c = next_cp;
                next_cp += 1;
                break :blk c;
            };
            var tmp: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
            self.byte_to_cp_utf8[b][0] = tmp[0];
            if (n > 1) self.byte_to_cp_utf8[b][1] = tmp[1];
            self.byte_to_cp_len[b] = @intCast(n);
            if (cp < 512) {
                self.cp_to_byte[cp] = @intCast(b);
                self.cp_valid[cp] = true;
            }
        }
    }

    fn decodeByteLevel(self: *const Tokenizer, piece: []const u8) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.a);
        var it = (std.unicode.Utf8View.init(piece) catch {
            return self.a.dupe(u8, piece);
        }).iterator();
        while (it.nextCodepoint()) |cp| {
            if (cp < 512 and self.cp_valid[cp]) {
                try out.append(self.a, self.cp_to_byte[cp]);
            } else {
                var buf: [4]u8 = undefined;
                const n = std.unicode.utf8Encode(cp, &buf) catch continue;
                try out.appendSlice(self.a, buf[0..n]);
            }
        }
        return out.toOwnedSlice(self.a);
    }

    pub fn loadFromGguf(a: std.mem.Allocator, gf: *const gguf.GgufFile) !Tokenizer {
        const toks_kv = gf.getKv("tokenizer.ggml.tokens") orelse return error.MissingTokenizer;
        const toks = switch (toks_kv) {
            .str_arr => |arr| arr,
            else => return error.InvalidTokenizer,
        };
        const merges_arr: [][]u8 = if (gf.getKv("tokenizer.ggml.merges")) |mkv| switch (mkv) {
            .str_arr => |arr| arr,
            else => &.{},
        } else &.{};
        const ttypes: []i32 = if (gf.getKv("tokenizer.ggml.token_type")) |tkv| switch (tkv) {
            .i32_arr => |arr| arr,
            else => &.{},
        } else &.{};

        var self = Tokenizer{
            .a = a,
            .vocab_size = toks.len,
            .bos_id = gf.getU32("tokenizer.ggml.bos_token_id") orelse 151643,
            .eos_id = gf.getU32("tokenizer.ggml.eos_token_id") orelse 151645,
            .id_to_bytes = try a.alloc([]u8, toks.len),
        };
        for (self.id_to_bytes) |*slot| slot.* = &.{};
        errdefer self.deinit();

        self.initByteTables();
        try self.piece_to_id.ensureTotalCapacity(a, @intCast(toks.len));

        for (toks, 0..) |piece, idx| {
            const id: u32 = @intCast(idx);
            const tt: i32 = if (idx < ttypes.len) ttypes[idx] else 1;
            const is_special = (tt == 3 or tt == 4);

            if (!self.piece_to_id.contains(piece)) {
                try self.piece_to_id.put(a, try a.dupe(u8, piece), id);
            }
            self.id_to_bytes[idx] = if (is_special)
                try a.dupe(u8, piece)
            else
                try self.decodeByteLevel(piece);

            if (std.mem.eql(u8, piece, "<|im_start|>")) self.im_start_id = id;
            if (std.mem.eql(u8, piece, "<|im_end|>")) self.im_end_id = id;
        }

        for (0..256) |b| {
            const s = self.byte_to_cp_utf8[b][0..self.byte_to_cp_len[b]];
            if (self.piece_to_id.get(s)) |id| self.byte_token_id[b] = id;
        }

        if (merges_arr.len > 0) {
            try self.merges.ensureTotalCapacity(a, @intCast(merges_arr.len));
            var concat: std.ArrayList(u8) = .empty;
            defer concat.deinit(a);
            for (merges_arr, 0..) |line, rank| {
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                const l_piece = line[0..sp];
                const r_piece = line[sp + 1 ..];
                const lid = self.piece_to_id.get(l_piece) orelse continue;
                const rid = self.piece_to_id.get(r_piece) orelse continue;
                concat.clearRetainingCapacity();
                try concat.appendSlice(a, l_piece);
                try concat.appendSlice(a, r_piece);
                const mid = self.piece_to_id.get(concat.items) orelse continue;
                const key = packPair(lid, rid);
                if (!self.merges.contains(key)) {
                    try self.merges.put(a, key, .{
                        .rank = @intCast(rank),
                        .merged_id = mid,
                    });
                }
            }
        }
        return self;
    }

    fn parseByteToken(piece: []const u8) ?u8 {
        if (piece.len == 6 and std.mem.startsWith(u8, piece, "<0x") and piece[5] == '>') {
            return std.fmt.parseInt(u8, piece[3..5], 16) catch null;
        }
        return null;
    }

    fn decodeSpmPiece(self: *const Tokenizer, piece: []const u8) ![]u8 {
        if (parseByteToken(piece)) |b| {
            const out = try self.a.alloc(u8, 1);
            out[0] = b;
            return out;
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.a);
        var i: usize = 0;
        while (i < piece.len) {
            if (i + 3 <= piece.len and piece[i] == 0xE2 and piece[i + 1] == 0x96 and piece[i + 2] == 0x81) {
                try out.append(self.a, ' ');
                i += 3;
            } else {
                try out.append(self.a, piece[i]);
                i += 1;
            }
        }
        return out.toOwnedSlice(self.a);
    }

    /// Load ByteLevel BPE tokenizer directly from embedded `.xdna` v1 `tok.vocab` + `tok.merges` blobs!
    pub fn loadFromBlobs(
        a: std.mem.Allocator,
        bos_id: u32,
        eos_id: u32,
        vocab_blob: []const u8,
        merges_blob: []const u8,
    ) !Tokenizer {
        if (vocab_blob.len < 4) return error.InvalidTokenizer;
        const n_tok: usize = std.mem.readInt(u32, vocab_blob[0..4], .little);
        var self = Tokenizer{
            .a = a,
            .vocab_size = n_tok,
            .bos_id = bos_id,
            .eos_id = eos_id,
            .id_to_bytes = try a.alloc([]u8, n_tok),
        };
        for (self.id_to_bytes) |*slot| slot.* = &.{};
        errdefer self.deinit();

        self.initByteTables();
        try self.piece_to_id.ensureTotalCapacity(a, @intCast(n_tok));

        // Standard ByteLevel BPE
        self.is_spm = false;

        var p: usize = 4;
        for (0..n_tok) |idx| {
            if (p + 3 > vocab_blob.len) return error.InvalidTokenizer;
            const is_special = vocab_blob[p] != 0;
            const plen: usize = std.mem.readInt(u16, vocab_blob[p + 1 ..][0..2], .little);
            p += 3;
            if (p + plen > vocab_blob.len) return error.InvalidTokenizer;
            const piece = vocab_blob[p .. p + plen];
            p += plen;

            const id: u32 = @intCast(idx);
            const pdup = try a.dupe(u8, piece);
            if (!self.piece_to_id.contains(piece)) {
                try self.piece_to_id.put(a, pdup, id);
            } else {
                a.free(pdup);
            }
            if (false) {
                self.id_to_piece[idx] = try a.dupe(u8, piece);
                if (parseByteToken(piece)) |bv| self.byte_token_id[bv] = id;
                self.id_to_bytes[idx] = if (is_special and parseByteToken(piece) == null)
                    try a.dupe(u8, piece)
                else
                    try self.decodeSpmPiece(piece);
                if (std.mem.eql(u8, piece, "<|turn>")) self.turn_start_id = id;
                if (std.mem.eql(u8, piece, "<turn|>")) self.turn_end_id = id;
                if (std.mem.eql(u8, piece, "<|channel>")) self.channel_start_id = id;
                if (std.mem.eql(u8, piece, "<channel|>")) self.channel_end_id = id;
                if (std.mem.eql(u8, piece, "<|tool>")) self.tool_open_id = id;
                if (std.mem.eql(u8, piece, "<tool|>")) self.tool_close_id = id;
                if (std.mem.eql(u8, piece, "<|\"|>")) self.tool_quote_id = id;
                if (std.mem.eql(u8, piece, "<|think|>")) self.think_id = id;
            } else {
                self.id_to_bytes[idx] = if (is_special)
                    try a.dupe(u8, piece)
                else
                    try self.decodeByteLevel(piece);
                if (std.mem.eql(u8, piece, "<|im_start|>")) self.im_start_id = id;
                if (std.mem.eql(u8, piece, "<|im_end|>")) self.im_end_id = id;
            }
        }

        if (true) {
            for (0..256) |b| {
                const s = self.byte_to_cp_utf8[b][0..self.byte_to_cp_len[b]];
                if (self.piece_to_id.get(s)) |id| self.byte_token_id[b] = id;
            }
        }

        if (merges_blob.len >= 4) {
            const n_merges: usize = std.mem.readInt(u32, merges_blob[0..4], .little);
            try self.merges.ensureTotalCapacity(a, @intCast(n_merges));
            var mp: usize = 4;
            var concat: std.ArrayList(u8) = .empty;
            defer concat.deinit(a);
            for (0..n_merges) |rank| {
                if (mp + 2 > merges_blob.len) break;
                const mlen: usize = std.mem.readInt(u16, merges_blob[mp..][0..2], .little);
                mp += 2;
                if (mp + mlen > merges_blob.len) break;
                const line = merges_blob[mp .. mp + mlen];
                mp += mlen;
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                const l_piece = line[0..sp];
                const r_piece = line[sp + 1 ..];
                const lid = self.piece_to_id.get(l_piece) orelse continue;
                const rid = self.piece_to_id.get(r_piece) orelse continue;
                concat.clearRetainingCapacity();
                try concat.appendSlice(a, l_piece);
                try concat.appendSlice(a, r_piece);
                const mid = self.piece_to_id.get(concat.items) orelse continue;
                const key = packPair(lid, rid);
                if (!self.merges.contains(key)) {
                    try self.merges.put(a, key, .{
                        .rank = @intCast(rank),
                        .merged_id = mid,
                    });
                }
            }
        }
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        var it = self.piece_to_id.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.piece_to_id.deinit(self.a);
        self.merges.deinit(self.a);
        self.spm_merges.deinit(self.a);
        for (self.spm_specials.items) |sp| self.a.free(sp.content);
        self.spm_specials.deinit(self.a);
        for (self.id_to_bytes) |b| {
            if (b.len > 0) self.a.free(b);
        }
        self.a.free(self.id_to_bytes);
        if (self.id_to_piece.len > 0) {
            for (self.id_to_piece) |b| {
                if (b.len > 0) self.a.free(b);
            }
            self.a.free(self.id_to_piece);
        }
    }

    /// Load a SentencePiece-style BPE tokenizer (`Replace(" " -> "\u2581")` + `<0xXX>` byte fallback)
    /// from compact `.xdna` blobs produced by `hfJsonToSpmBlobs`.
    pub fn loadFromBlobsGemmaSpm(a: std.mem.Allocator, bos_id: u32, eos_id: u32, vocab_blob: []const u8, merges_blob: []const u8) !Tokenizer {
        if (vocab_blob.len < 4) return error.InvalidTokenizer;
        const n_tok: usize = std.mem.readInt(u32, vocab_blob[0..4], .little);
        var self = Tokenizer{
            .a = a,
            .vocab_size = n_tok,
            .bos_id = bos_id,
            .eos_id = eos_id,
            .is_spm = true,
            .id_to_bytes = try a.alloc([]u8, n_tok),
        };
        for (self.id_to_bytes) |*slot| slot.* = &.{};
        errdefer self.deinit();

        try self.piece_to_id.ensureTotalCapacity(a, @intCast(n_tok));

        var p: usize = 4;
        for (0..n_tok) |idx| {
            if (p + 3 > vocab_blob.len) return error.InvalidTokenizer;
            const is_special = vocab_blob[p] != 0;
            const plen: usize = std.mem.readInt(u16, vocab_blob[p + 1 ..][0..2], .little);
            p += 3;
            if (p + plen > vocab_blob.len) return error.InvalidTokenizer;
            const piece = vocab_blob[p .. p + plen];
            p += plen;

            const id: u32 = @intCast(idx);
            if (!self.piece_to_id.contains(piece)) {
                try self.piece_to_id.put(a, try a.dupe(u8, piece), id);
            }
            if (parseByteToken(piece)) |bv| {
                self.byte_token_id[bv] = id;
            }
            if (is_special and plen > 0) {
                try self.spm_specials.append(a, .{
                    .content = try a.dupe(u8, piece),
                    .id = id,
                });
                self.id_to_bytes[idx] = try a.dupe(u8, piece);
            } else {
                self.id_to_bytes[idx] = try self.decodeSpmPiece(piece);
            }
        }

        // Longest special token first for greedy prefix matching.
        std.mem.sort(SpmSpecial, self.spm_specials.items, {}, struct {
            fn lessThan(_: void, lhs: SpmSpecial, rhs: SpmSpecial) bool {
                return lhs.content.len > rhs.content.len;
            }
        }.lessThan);

        if (merges_blob.len >= 4) {
            const n_merges: usize = std.mem.readInt(u32, merges_blob[0..4], .little);
            try self.spm_merges.ensureTotalCapacity(a, @intCast(n_merges));
            var mp: usize = 4;
            var concat: std.ArrayList(u8) = .empty;
            defer concat.deinit(a);
            for (0..n_merges) |rank| {
                if (mp + 2 > merges_blob.len) break;
                const l_len: usize = std.mem.readInt(u16, merges_blob[mp..][0..2], .little);
                mp += 2;
                if (mp + l_len + 2 > merges_blob.len) break;
                const l_piece = merges_blob[mp .. mp + l_len];
                mp += l_len;
                const r_len: usize = std.mem.readInt(u16, merges_blob[mp..][0..2], .little);
                mp += 2;
                if (mp + r_len > merges_blob.len) break;
                const r_piece = merges_blob[mp .. mp + r_len];
                mp += r_len;

                const lid = self.piece_to_id.get(l_piece) orelse continue;
                const rid = self.piece_to_id.get(r_piece) orelse continue;
                concat.clearRetainingCapacity();
                try concat.appendSlice(a, l_piece);
                try concat.appendSlice(a, r_piece);
                const mid = self.piece_to_id.get(concat.items) orelse continue;
                const key = packPair(lid, rid);
                if (!self.spm_merges.contains(key)) {
                    try self.spm_merges.put(a, key, .{
                        .rank = @intCast(rank),
                        .merged_id = mid,
                    });
                }
            }
        }
        return self;
    }

    const BpeCandidate = struct {
        rank: u32,
        left: u32,
        right: u32,
        merged_id: u32,
        left_tok: u32,
        right_tok: u32,

        inline fn lessThan(a: BpeCandidate, b: BpeCandidate) bool {
            return a.rank < b.rank or (a.rank == b.rank and a.left < b.left);
        }
    };

    const BpeScratch = struct {
        prev: std.ArrayList(u32) = .empty,
        next: std.ArrayList(u32) = .empty,
        heap: std.ArrayList(BpeCandidate) = .empty,

        fn deinit(self: *BpeScratch, a: std.mem.Allocator) void {
            self.prev.deinit(a);
            self.next.deinit(a);
            self.heap.deinit(a);
        }

        inline fn heapPush(self: *BpeScratch, a: std.mem.Allocator, item: BpeCandidate) !void {
            try self.heap.append(a, item);
            var idx = self.heap.items.len - 1;
            const items = self.heap.items;
            while (idx > 0) {
                const parent = (idx - 1) >> 1;
                if (!BpeCandidate.lessThan(item, items[parent])) break;
                items[idx] = items[parent];
                idx = parent;
            }
            items[idx] = item;
        }

        inline fn heapPop(self: *BpeScratch) BpeCandidate {
            const items = self.heap.items;
            const top = items[0];
            const last = items[items.len - 1];
            self.heap.items.len -= 1;
            const len = self.heap.items.len;
            if (len > 0) {
                var idx: usize = 0;
                while (true) {
                    const left = (idx << 1) + 1;
                    if (left >= len) break;
                    const right = left + 1;
                    var smallest = left;
                    if (right < len and BpeCandidate.lessThan(items[right], items[left])) {
                        smallest = right;
                    }
                    if (!BpeCandidate.lessThan(items[smallest], last)) break;
                    items[idx] = items[smallest];
                    idx = smallest;
                }
                items[idx] = last;
            }
            return top;
        }
    };

    /// Bit-exact BPE merge engine: tight in-place scan for small chunks (<= 16 syms),
    /// and O(N log N) doubly-linked list + binary min-heap ordered by `(rank, left_pos)` for larger inputs.
    fn bpeMergeToOut(
        a: std.mem.Allocator,
        syms: *std.ArrayList(u32),
        merges_map: *const std.AutoHashMapUnmanaged(u64, SpmMerge),
        scratch: *BpeScratch,
        out: *std.ArrayList(u32),
    ) !void {
        const n = syms.items.len;
        if (n == 0) return;
        if (n == 1 or merges_map.count() == 0) {
            try out.appendSlice(a, syms.items);
            return;
        }
        if (n <= 16) {
            while (syms.items.len >= 2) {
                var best_rank: u32 = std.math.maxInt(u32);
                var best_idx: usize = std.math.maxInt(usize);
                var best_mid: u32 = 0;
                for (0..syms.items.len - 1) |i| {
                    if (merges_map.get(packPair(syms.items[i], syms.items[i + 1]))) |m| {
                        if (m.rank < best_rank) {
                            best_rank = m.rank;
                            best_idx = i;
                            best_mid = m.merged_id;
                        }
                    }
                }
                if (best_idx == std.math.maxInt(usize)) break;
                syms.items[best_idx] = best_mid;
                _ = syms.orderedRemove(best_idx + 1);
            }
            try out.appendSlice(a, syms.items);
            return;
        }

        const NONE: u32 = std.math.maxInt(u32);
        std.debug.assert(n < NONE);

        try scratch.prev.resize(a, n);
        try scratch.next.resize(a, n);
        scratch.heap.clearRetainingCapacity();

        const prev = scratch.prev.items;
        const next = scratch.next.items;
        const s = syms.items;

        for (0..n) |i| {
            prev[i] = if (i == 0) NONE else @intCast(i - 1);
            next[i] = if (i + 1 < n) @intCast(i + 1) else NONE;
        }

        for (0..n - 1) |i| {
            if (merges_map.get(packPair(s[i], s[i + 1]))) |m| {
                try scratch.heapPush(a, .{
                    .rank = m.rank,
                    .left = @intCast(i),
                    .right = @intCast(i + 1),
                    .merged_id = m.merged_id,
                    .left_tok = s[i],
                    .right_tok = s[i + 1],
                });
            }
        }

        while (scratch.heap.items.len > 0) {
            const c = scratch.heapPop();
            const u = c.left;
            const v = c.right;
            if (next[u] != v or s[u] != c.left_tok or s[v] != c.right_tok) continue;

            const rnext = next[v];
            s[u] = c.merged_id;
            next[u] = rnext;
            if (rnext != NONE) prev[rnext] = u;
            next[v] = NONE;
            prev[v] = NONE;

            const lprev = prev[u];
            if (lprev != NONE) {
                if (merges_map.get(packPair(s[lprev], s[u]))) |m| {
                    try scratch.heapPush(a, .{
                        .rank = m.rank,
                        .left = lprev,
                        .right = u,
                        .merged_id = m.merged_id,
                        .left_tok = s[lprev],
                        .right_tok = s[u],
                    });
                }
            }
            if (rnext != NONE) {
                if (merges_map.get(packPair(s[u], s[rnext]))) |m| {
                    try scratch.heapPush(a, .{
                        .rank = m.rank,
                        .left = u,
                        .right = rnext,
                        .merged_id = m.merged_id,
                        .left_tok = s[u],
                        .right_tok = s[rnext],
                    });
                }
            }
        }

        var cur: u32 = 0;
        while (cur != NONE) {
            try out.append(a, s[cur]);
            cur = next[cur];
        }
    }

    fn encodeGemmaSpmPlain(self: *const Tokenizer, plain: []const u8, out: *std.ArrayList(u32)) !void {
        if (plain.len == 0) return;
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(self.a);
        try syms.ensureTotalCapacity(self.a, plain.len);

        const space_id = self.piece_to_id.get("\xe2\x96\x81") orelse self.byte_token_id[' '];
        var i: usize = 0;
        while (i < plain.len) {
            if (plain[i] == ' ') {
                try syms.append(self.a, space_id);
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(plain[i]) catch 1;
            const end = @min(i + cp_len, plain.len);
            const slice = plain[i..end];
            if (self.piece_to_id.get(slice)) |tid| {
                try syms.append(self.a, tid);
            } else {
                for (slice) |b| try syms.append(self.a, self.byte_token_id[b]);
            }
            i = end;
        }

        var scratch: BpeScratch = .{};
        defer scratch.deinit(self.a);
        try bpeMergeToOut(self.a, &syms, &self.spm_merges, &scratch, out);
    }

    /// Encode text with Gemma SentencePiece BPE (`" " -> "\u2581"`, UTF-8 `<0xXX>` byte fallback,
    /// special added tokens, and optional `<bos>` / `<eos>` wrapping).
    pub fn encodeGemmaSpm(self: *const Tokenizer, text: []const u8, add_bos_eos: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(self.a);
        if (add_bos_eos) try out.append(self.a, self.bos_id);

        var pos: usize = 0;
        while (pos < text.len) {
            var matched_len: usize = 0;
            var matched_id: u32 = 0;
            for (self.spm_specials.items) |sp| {
                if (std.mem.startsWith(u8, text[pos..], sp.content)) {
                    matched_len = sp.content.len;
                    matched_id = sp.id;
                    break;
                }
            }
            if (matched_len > 0) {
                try out.append(self.a, matched_id);
                pos += matched_len;
                continue;
            }
            var nxt: usize = text.len;
            for (self.spm_specials.items) |sp| {
                if (std.mem.indexOf(u8, text[pos..], sp.content)) |rel| {
                    if (pos + rel < nxt) nxt = pos + rel;
                }
            }
            try self.encodeGemmaSpmPlain(text[pos..nxt], &out);
            pos = nxt;
        }

        if (add_bos_eos) try out.append(self.a, self.eos_id);
        return out.toOwnedSlice(self.a);
    }

    pub fn decodeToken(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.vocab_size) return "";
        return self.id_to_bytes[id];
    }

    inline fn isLetterByte(c: u8) bool {
        return std.ascii.isAlphabetic(c) or c >= 0x80;
    }

    inline fn isSpaceByte(c: u8) bool {
        return c == ' ' or c == '\t' or c == '\n' or c == '\r' or c == 0x0b or c == 0x0c;
    }

    inline fn isNewlineByte(c: u8) bool {
        return c == '\n' or c == '\r';
    }

    inline fn isPunctByte(c: u8) bool {
        return !isSpaceByte(c) and !isLetterByte(c) and !std.ascii.isDigit(c);
    }

    /// Pre-tokenizer chunker supporting both single-digit (`Qwen3.5`) and 3-digit-grouped (`LFM3`, `\p{N}{1,3}`) rules.
    pub fn pretokNextChunk(text: []const u8, start: usize, digit_group_3: bool) usize {
        var pos = start;
        const c = text[pos];

        // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if (c == '\'') {
            if (pos + 2 < text.len) {
                const c1 = std.ascii.toLower(text[pos + 1]);
                const c2 = std.ascii.toLower(text[pos + 2]);
                if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                    return pos + 3;
                }
            }
            if (pos + 1 < text.len) {
                const c1 = std.ascii.toLower(text[pos + 1]);
                if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
                    return pos + 2;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (isLetterByte(c)) {
            pos += 1;
            while (pos < text.len and isLetterByte(text[pos])) : (pos += 1) {}
            return pos;
        }
        if (!isNewlineByte(c) and !std.ascii.isDigit(c) and pos + 1 < text.len and isLetterByte(text[pos + 1])) {
            pos += 2;
            while (pos < text.len and isLetterByte(text[pos])) : (pos += 1) {}
            return pos;
        }

        // 3. \p{N} (single digit) or \p{N}{1,3}
        if (std.ascii.isDigit(c)) {
            pos += 1;
            if (digit_group_3) {
                var cnt: usize = 1;
                while (cnt < 3 and pos < text.len and std.ascii.isDigit(text[pos])) : (cnt += 1) {
                    pos += 1;
                }
            }
            return pos;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (isPunctByte(c) or (c == ' ' and pos + 1 < text.len and isPunctByte(text[pos + 1]))) {
            if (c == ' ') pos += 1;
            while (pos < text.len and isPunctByte(text[pos])) : (pos += 1) {}
            while (pos < text.len and isNewlineByte(text[pos])) : (pos += 1) {}
            return pos;
        }

        // 5/6/7. Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
        var ws_end = pos;
        var last_nl: ?usize = null;
        while (ws_end < text.len and isSpaceByte(text[ws_end])) : (ws_end += 1) {
            if (isNewlineByte(text[ws_end])) last_nl = ws_end;
        }
        if (last_nl) |nl| {
            return nl + 1;
        }
        if (ws_end == text.len) {
            return ws_end;
        }
        if (ws_end - start > 1) {
            return ws_end - 1;
        }
        return start + 1;
    }

    /// Exact Qwen3.5 / GPT-4 (`LLAMA_VOCAB_PRE_TYPE_QWEN35`) regex chunker.
    pub fn qwen35NextChunk(text: []const u8, start: usize) usize {
        return pretokNextChunk(text, start, false);
    }

    /// Encode plain text (no special tags) via byte-level BPE over exact regex pre-tokenizer chunks.
    pub fn encodeText(self: *const Tokenizer, text: []const u8, out: *std.ArrayList(u32)) !void {
        var pos: usize = 0;
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(self.a);
        var scratch: BpeScratch = .{};
        defer scratch.deinit(self.a);

        while (pos < text.len) {
            const start = pos;
            pos = pretokNextChunk(text, start, self.digit_group_3);
            const chunk = text[start..pos];
            syms.clearRetainingCapacity();
            for (chunk) |b| try syms.append(self.a, self.byte_token_id[b]);
            try bpeMergeToOut(self.a, &syms, &self.merges, &scratch, out);
        }
    }

    pub const ChatMessage = struct {
        role: []const u8,
        content: []const u8,
    };

    /// Encode a multi-turn Qwen ChatML conversation (`system`, `user`, `assistant`, `tool`)
    /// into token IDs, appending `<|im_start|>assistant\n` (and optional empty `<think>` block).
    pub fn encodeQwenMessages(self: *const Tokenizer, messages: []const ChatMessage, no_think: bool) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(self.a);
        const im_s = self.im_start_id orelse self.bos_id;
        const im_e = self.im_end_id orelse self.eos_id;

        for (messages) |msg| {
            try ids.append(self.a, im_s);
            if (std.mem.eql(u8, msg.role, "tool")) {
                try self.encodeText("user\n<tool_response>\n", &ids);
                try self.encodeText(msg.content, &ids);
                try self.encodeText("\n</tool_response>", &ids);
            } else {
                try self.encodeText(msg.role, &ids);
                try self.encodeText("\n", &ids);
                if (no_think and std.mem.eql(u8, msg.role, "assistant") and !std.mem.startsWith(u8, msg.content, "<think>")) {
                    if (self.piece_to_id.get("<think>")) |tid| {
                        if (self.piece_to_id.get("</think>")) |etid| {
                            try ids.append(self.a, tid);
                            try self.encodeText("\n\n", &ids);
                            try ids.append(self.a, etid);
                            try self.encodeText("\n\n", &ids);
                        }
                    }
                }
                try self.encodeText(msg.content, &ids);
            }
            try ids.append(self.a, im_e);
            try self.encodeText("\n", &ids);
        }
        try ids.append(self.a, im_s);
        try self.encodeText("assistant\n", &ids);
        if (no_think) {
            if (self.piece_to_id.get("<think>")) |tid| {
                if (self.piece_to_id.get("</think>")) |etid| {
                    try ids.append(self.a, tid);
                    try self.encodeText("\n\n", &ids);
                    try ids.append(self.a, etid);
                    try self.encodeText("\n\n", &ids);
                }
            }
        } else if (self.piece_to_id.get("<think>")) |tid| {
            try ids.append(self.a, tid);
            try self.encodeText("\n", &ids);
        }
        return ids.toOwnedSlice(self.a);
    }

    /// Encode a single-turn Qwen chat prompt:
    /// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`
    /// Optionally appends `<think>\n\n</think>\n\n` when `no_think` is true (Qwen3 fast direct mode).
    pub fn encodeQwenChat(self: *const Tokenizer, prompt: []const u8, no_think: bool) ![]u32 {
        const msgs = [1]ChatMessage{.{ .role = "user", .content = prompt }};
        return self.encodeQwenMessages(&msgs, no_think);
    }

    /// Encode a multi-turn LFM3 chat prompt matching `LiquidAI/LFM3-1.7B` `chat_template.jinja`:
    ///   `<|startoftext|><|im_start|>role\ncontent<|im_end|>\n...<|im_start|>assistant\n<think>[</think>]`
    pub fn encodeLfm3Messages(self: *const Tokenizer, messages: []const ChatMessage, enable_thinking: bool) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(self.a);
        const id_bos = self.piece_to_id.get("<|startoftext|>") orelse self.bos_id;
        const im_s = self.im_start_id orelse self.piece_to_id.get("<|im_start|>") orelse self.bos_id;
        const im_e = self.im_end_id orelse self.piece_to_id.get("<|im_end|>") orelse self.eos_id;
        const th_open = self.piece_to_id.get("<think>");
        const th_close = self.piece_to_id.get("</think>");

        try ids.append(self.a, id_bos);
        for (messages) |msg| {
            try ids.append(self.a, im_s);
            try self.encodeText(msg.role, &ids);
            try self.encodeText("\n", &ids);
            if (std.mem.eql(u8, msg.role, "assistant")) {
                if (!std.mem.startsWith(u8, msg.content, "<think>") and th_open != null and th_close != null) {
                    try ids.append(self.a, th_open.?);
                    try ids.append(self.a, th_close.?);
                }
            }
            try self.encodeText(msg.content, &ids);
            try ids.append(self.a, im_e);
            try self.encodeText("\n", &ids);
        }
        try ids.append(self.a, im_s);
        try self.encodeText("assistant\n", &ids);
        if (th_open) |t_id| try ids.append(self.a, t_id);
        if (!enable_thinking) {
            if (th_close) |c_id| try ids.append(self.a, c_id);
        }
        return ids.toOwnedSlice(self.a);
    }

    /// Encode a multi-turn Hunyuan Dense / Hy-MT2 / Hy-MT3 chat prompt using the exact official
    /// `chat_template.jinja`:
    ///   `<｜hy_begin▁of▁sentence｜>[{system}<｜hy_place▁holder▁no▁3｜>]`
    ///   `<｜hy_User｜>{user}<｜hy_Assistant｜>[{assistant}<｜hy_place▁holder▁no▁2｜>]...`
    pub fn encodeHunyuanMessages(self: *const Tokenizer, messages: []const ChatMessage) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(self.a);

        const id_bos = self.piece_to_id.get("<｜hy_begin▁of▁sentence｜>") orelse self.bos_id;
        const id_sys_end = self.piece_to_id.get("<｜hy_place▁holder▁no▁3｜>") orelse 120021;
        const id_user = self.piece_to_id.get("<｜hy_User｜>") orelse 120006;
        const id_asst = self.piece_to_id.get("<｜hy_Assistant｜>") orelse 120007;
        const id_eos = self.piece_to_id.get("<｜hy_place▁holder▁no▁2｜>") orelse self.eos_id;

        try ids.append(self.a, id_bos);
        var start_idx: usize = 0;
        if (messages.len > 0 and std.mem.eql(u8, messages[0].role, "system")) {
            try self.encodeText(messages[0].content, &ids);
            try ids.append(self.a, id_sys_end);
            start_idx = 1;
        }
        for (messages[start_idx..]) |msg| {
            if (std.mem.eql(u8, msg.role, "user")) {
                try ids.append(self.a, id_user);
                try self.encodeText(msg.content, &ids);
            } else if (std.mem.eql(u8, msg.role, "assistant")) {
                try ids.append(self.a, id_asst);
                try self.encodeText(msg.content, &ids);
                try ids.append(self.a, id_eos);
            }
        }
        try ids.append(self.a, id_asst);
        return ids.toOwnedSlice(self.a);
    }

    /// Convert a Hugging Face `tokenizer.json` into TriHelix's compact `tok.vocab` + `tok.merges` blobs.
    pub fn hfJsonToBlobs(
        a: std.mem.Allocator,
        json_bytes: []const u8,
    ) !struct { vocab_blob: []u8, merges_blob: []u8, vocab_size: usize } {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const model = (root.get("model") orelse return error.InvalidTokenizer).object;
        const vocab_obj = (model.get("vocab") orelse return error.InvalidTokenizer).object;

        var max_id: usize = 0;
        var vit = vocab_obj.iterator();
        while (vit.next()) |e| {
            const id: usize = @intCast(e.value_ptr.*.integer);
            if (id + 1 > max_id) max_id = id + 1;
        }
        if (root.get("added_tokens")) |at_val| {
            for (at_val.array.items) |item| {
                const id: usize = @intCast(item.object.get("id").?.integer);
                if (id + 1 > max_id) max_id = id + 1;
            }
        }
        if (max_id == 0) return error.InvalidTokenizer;

        const pieces = try a.alloc([]const u8, max_id);
        defer a.free(pieces);
        const specials = try a.alloc(u8, max_id);
        defer a.free(specials);
        @memset(pieces, "");
        @memset(specials, 0);

        var vit2 = vocab_obj.iterator();
        while (vit2.next()) |e| {
            const id: usize = @intCast(e.value_ptr.*.integer);
            pieces[id] = e.key_ptr.*;
        }
        if (root.get("added_tokens")) |at_val| {
            for (at_val.array.items) |item| {
                const obj = item.object;
                const id: usize = @intCast(obj.get("id").?.integer);
                pieces[id] = obj.get("content").?.string;
                const is_sp = if (obj.get("special")) |sv| sv.bool else false;
                specials[id] = if (is_sp) 1 else 0;
            }
        }

        var vblob: std.ArrayList(u8) = .empty;
        errdefer vblob.deinit(a);
        try vblob.appendSlice(a, &std.mem.toBytes(@as(u32, @intCast(max_id))));
        for (0..max_id) |id| {
            const p = pieces[id];
            const plen: u16 = @intCast(@min(p.len, std.math.maxInt(u16)));
            try vblob.append(a, specials[id]);
            try vblob.appendSlice(a, &std.mem.toBytes(plen));
            try vblob.appendSlice(a, p[0..plen]);
        }

        var mblob: std.ArrayList(u8) = .empty;
        errdefer mblob.deinit(a);
        if (model.get("merges")) |m_val| {
            const merges_arr = m_val.array.items;
            try mblob.appendSlice(a, &std.mem.toBytes(@as(u32, @intCast(merges_arr.len))));
            for (merges_arr) |m_item| {
                switch (m_item) {
                    .string => |line| {
                        const mlen: u16 = @intCast(@min(line.len, std.math.maxInt(u16)));
                        try mblob.appendSlice(a, &std.mem.toBytes(mlen));
                        try mblob.appendSlice(a, line[0..mlen]);
                    },
                    .array => |pair| {
                        if (pair.items.len >= 2) {
                            const l = pair.items[0].string;
                            const r = pair.items[1].string;
                            const mlen: u16 = @intCast(@min(l.len + 1 + r.len, std.math.maxInt(u16)));
                            try mblob.appendSlice(a, &std.mem.toBytes(mlen));
                            try mblob.appendSlice(a, l);
                            try mblob.append(a, ' ');
                            try mblob.appendSlice(a, r);
                        }
                    },
                    else => {},
                }
            }
        } else {
            try mblob.appendSlice(a, &std.mem.toBytes(@as(u32, 0)));
        }

        return .{
            .vocab_blob = try vblob.toOwnedSlice(a),
            .merges_blob = try mblob.toOwnedSlice(a),
            .vocab_size = max_id,
        };
    }

    /// Binary-safe converter from HuggingFace `tokenizer.json` to Gemma SentencePiece BPE blobs.
    /// Encodes merges as `[u16 l_len][l][u16 r_len][r]` so merges containing spaces stay unambiguous.
    pub fn hfJsonToSpmBlobs(
        a: std.mem.Allocator,
        json_bytes: []const u8,
    ) !struct { vocab_blob: []u8, merges_blob: []u8, vocab_size: usize } {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, json_bytes, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const model = (root.get("model") orelse return error.InvalidTokenizer).object;
        const vocab_obj = (model.get("vocab") orelse return error.InvalidTokenizer).object;

        var max_id: usize = 0;
        var vit = vocab_obj.iterator();
        while (vit.next()) |e| {
            const id: usize = @intCast(e.value_ptr.*.integer);
            if (id + 1 > max_id) max_id = id + 1;
        }
        if (root.get("added_tokens")) |at_val| {
            for (at_val.array.items) |item| {
                const id: usize = @intCast(item.object.get("id").?.integer);
                if (id + 1 > max_id) max_id = id + 1;
            }
        }
        if (max_id == 0) return error.InvalidTokenizer;

        const pieces = try a.alloc([]const u8, max_id);
        defer a.free(pieces);
        const specials = try a.alloc(u8, max_id);
        defer a.free(specials);
        @memset(pieces, "");
        @memset(specials, 0);

        var vit2 = vocab_obj.iterator();
        while (vit2.next()) |e| {
            const id: usize = @intCast(e.value_ptr.*.integer);
            pieces[id] = e.key_ptr.*;
        }
        if (root.get("added_tokens")) |at_val| {
            for (at_val.array.items) |item| {
                const obj = item.object;
                const id: usize = @intCast(obj.get("id").?.integer);
                pieces[id] = obj.get("content").?.string;
                const is_sp = if (obj.get("special")) |sv| sv.bool else false;
                specials[id] = if (is_sp) 1 else 0;
            }
        }

        var vblob: std.ArrayList(u8) = .empty;
        errdefer vblob.deinit(a);
        try vblob.appendSlice(a, &std.mem.toBytes(@as(u32, @intCast(max_id))));
        for (0..max_id) |id| {
            const p = pieces[id];
            const plen: u16 = @intCast(@min(p.len, std.math.maxInt(u16)));
            try vblob.append(a, specials[id]);
            try vblob.appendSlice(a, &std.mem.toBytes(plen));
            try vblob.appendSlice(a, p[0..plen]);
        }

        var mblob: std.ArrayList(u8) = .empty;
        errdefer mblob.deinit(a);
        if (model.get("merges")) |m_val| {
            const merges_arr = m_val.array.items;
            try mblob.appendSlice(a, &std.mem.toBytes(@as(u32, @intCast(merges_arr.len))));
            for (merges_arr) |m_item| {
                var l: []const u8 = "";
                var r: []const u8 = "";
                switch (m_item) {
                    .string => |line| {
                        const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                        l = line[0..sp];
                        r = line[sp + 1 ..];
                    },
                    .array => |pair| {
                        if (pair.items.len < 2) continue;
                        l = pair.items[0].string;
                        r = pair.items[1].string;
                    },
                    else => continue,
                }
                const l_len: u16 = @intCast(@min(l.len, std.math.maxInt(u16)));
                const r_len: u16 = @intCast(@min(r.len, std.math.maxInt(u16)));
                try mblob.appendSlice(a, &std.mem.toBytes(l_len));
                try mblob.appendSlice(a, l[0..l_len]);
                try mblob.appendSlice(a, &std.mem.toBytes(r_len));
                try mblob.appendSlice(a, r[0..r_len]);
            }
        } else {
            try mblob.appendSlice(a, &std.mem.toBytes(@as(u32, 0)));
        }

        return .{
            .vocab_blob = try vblob.toOwnedSlice(a),
            .merges_blob = try mblob.toOwnedSlice(a),
            .vocab_size = max_id,
        };
    }
};

test "qwen35NextChunk matches llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 on JSON and contractions" {
    const sample = "{\"tool\":\"get_weather\",\"location\":\"Helsinki\"}";
    const expected = [_][]const u8{
        "{\"", "tool", "\":\"", "get", "_weather", "\",\"", "location", "\":\"", "Helsinki", "\"}",
    };
    var pos: usize = 0;
    var idx: usize = 0;
    while (pos < sample.len) : (idx += 1) {
        const next = Tokenizer.qwen35NextChunk(sample, pos);
        try std.testing.expect(idx < expected.len);
        try std.testing.expectEqualStrings(expected[idx], sample[pos..next]);
        pos = next;
    }
    try std.testing.expectEqual(expected.len, idx);
}

test "encodeHunyuanMessages emits official HunYuanDense special token sequence" {
    const a = std.testing.allocator;
    var tok = Tokenizer{
        .a = a,
        .vocab_size = 256,
        .bos_id = 120000,
        .eos_id = 120020,
        .id_to_bytes = try a.alloc([]u8, 256),
    };
    for (tok.id_to_bytes, 0..) |*slot, i| {
        slot.* = try a.alloc(u8, 1);
        slot.*[0] = @intCast(i);
    }
    defer tok.deinit();
    tok.initByteTables();
    for (0..256) |b| {
        const s = tok.byte_to_cp_utf8[b][0..tok.byte_to_cp_len[b]];
        try tok.piece_to_id.put(a, try a.dupe(u8, s), @intCast(b));
        tok.byte_token_id[b] = @intCast(b);
    }
    try tok.piece_to_id.put(a, try a.dupe(u8, "<｜hy_begin▁of▁sentence｜>"), 120000);
    try tok.piece_to_id.put(a, try a.dupe(u8, "<｜hy_User｜>"), 120006);
    try tok.piece_to_id.put(a, try a.dupe(u8, "<｜hy_Assistant｜>"), 120007);
    try tok.piece_to_id.put(a, try a.dupe(u8, "<｜hy_place▁holder▁no▁2｜>"), 120020);
    try tok.piece_to_id.put(a, try a.dupe(u8, "<｜hy_place▁holder▁no▁3｜>"), 120021);

    const msgs = [_]Tokenizer.ChatMessage{
        .{ .role = "system", .content = "S" },
        .{ .role = "user", .content = "Hi" },
    };
    const ids = try tok.encodeHunyuanMessages(&msgs);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 120000, 'S', 120021, 120006, 'H', 'i', 120007 }, ids);
}

test "hfJsonToBlobs round-trips vocab and merges into Tokenizer.loadFromBlobs" {
    const a = std.testing.allocator;
    const sample_json =
        \\{"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},"added_tokens":[{"id":3,"content":"<|im_end|>","special":true}]}
    ;
    const blobs = try Tokenizer.hfJsonToBlobs(a, sample_json);
    defer a.free(blobs.vocab_blob);
    defer a.free(blobs.merges_blob);
    try std.testing.expectEqual(@as(usize, 4), blobs.vocab_size);

    var tok = try Tokenizer.loadFromBlobs(a, 0, 3, blobs.vocab_blob, blobs.merges_blob);
    defer tok.deinit();
    try std.testing.expectEqual(@as(u32, 3), tok.im_end_id);
    try std.testing.expectEqual(@as(?u32, 2), tok.piece_to_id.get("ab"));
}

test "hfJsonToSpmBlobs and encodeGemmaSpm handle spaces, UTF-8 byte fallback, specials, and BPE ranks" {
    const a = std.testing.allocator;
    const sample_json =
        \\{"model":{"vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"\u2581":3,"h":4,"i":5,"\u2581h":6,"\u2581hi":7,"<0xE2>":8,"<0x82>":9,"<0xAC>":10},"merges":[["\u2581","h"],["\u2581h","i"]]},"added_tokens":[{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}]}
    ;
    const blobs = try Tokenizer.hfJsonToSpmBlobs(a, sample_json);
    defer a.free(blobs.vocab_blob);
    defer a.free(blobs.merges_blob);

    var tok = try Tokenizer.loadFromBlobsGemmaSpm(a, 2, 1, blobs.vocab_blob, blobs.merges_blob);
    defer tok.deinit();

    const ids = try tok.encodeGemmaSpm(" hi \xe2\x82\xac", true);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 7, 3, 8, 9, 10, 1 }, ids);
}

fn naiveBpeReference(
    a: std.mem.Allocator,
    initial: []const u32,
    merges_map: *const std.AutoHashMapUnmanaged(u64, SpmMerge),
) ![]u32 {
    var syms: std.ArrayList(u32) = .empty;
    errdefer syms.deinit(a);
    try syms.appendSlice(a, initial);
    while (syms.items.len >= 2) {
        var best_rank: u32 = std.math.maxInt(u32);
        var best_idx: usize = std.math.maxInt(usize);
        var best_mid: u32 = 0;
        for (0..syms.items.len - 1) |idx| {
            if (merges_map.get(packPair(syms.items[idx], syms.items[idx + 1]))) |m| {
                if (m.rank < best_rank) {
                    best_rank = m.rank;
                    best_idx = idx;
                    best_mid = m.merged_id;
                }
            }
        }
        if (best_idx == std.math.maxInt(usize)) break;
        syms.items[best_idx] = best_mid;
        _ = syms.orderedRemove(best_idx + 1);
    }
    return syms.toOwnedSlice(a);
}

test "O(N log N) BPE matches naive left-to-right reference bit-exact on ties, repeated chars, Unicode, and 32KB" {
    const a = std.testing.allocator;

    // 1. Direct stress on tie-breaking & cascading merges over repeated chars and mixed symbols
    var merges: std.AutoHashMapUnmanaged(u64, SpmMerge) = .empty;
    defer merges.deinit(a);
    // Token IDs: 1='a', 2='b', 3='c', 4='d', 10='aa', 11='aaa', 12='aaaa', 13='ab', 14='ba', 15='abab', 16='bc', 17='abc'
    try merges.put(a, packPair(1, 1), .{ .rank = 0, .merged_id = 10 }); // a+a -> aa
    try merges.put(a, packPair(10, 1), .{ .rank = 1, .merged_id = 11 }); // aa+a -> aaa (tests left tie-break on odd runs!)
    try merges.put(a, packPair(1, 10), .{ .rank = 2, .merged_id = 11 }); // a+aa -> aaa
    try merges.put(a, packPair(10, 10), .{ .rank = 3, .merged_id = 12 }); // aa+aa -> aaaa
    try merges.put(a, packPair(1, 2), .{ .rank = 4, .merged_id = 13 }); // a+b -> ab
    try merges.put(a, packPair(2, 1), .{ .rank = 5, .merged_id = 14 }); // b+a -> ba
    try merges.put(a, packPair(13, 13), .{ .rank = 6, .merged_id = 15 }); // ab+ab -> abab
    try merges.put(a, packPair(2, 3), .{ .rank = 7, .merged_id = 16 }); // b+c -> bc
    try merges.put(a, packPair(13, 3), .{ .rank = 8, .merged_id = 17 }); // ab+c -> abc

    const cases = [_][]const u32{
        &.{ 1, 1, 1 },
        &.{ 1, 1, 1, 1, 1 },
        &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }, // 17 a's (> 16 threshold)
        &.{ 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 3, 1, 1, 1, 2, 3 },
        &.{ 2, 1, 1, 1, 2, 3, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1, 2, 3, 4, 1, 1, 1, 1, 1, 1, 1 },
    };
    var scratch: Tokenizer.BpeScratch = .{};
    defer scratch.deinit(a);
    for (cases) |tc| {
        const ref = try naiveBpeReference(a, tc, &merges);
        defer a.free(ref);
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(a);
        try syms.appendSlice(a, tc);
        var got: std.ArrayList(u32) = .empty;
        defer got.deinit(a);
        try Tokenizer.bpeMergeToOut(a, &syms, &merges, &scratch, &got);
        try std.testing.expectEqualSlices(u32, ref, got.items);
    }

    // 2. End-to-end SPM and ByteLevel BPE parity on ASCII, Unicode, repeated runs, and 32 KB input
    const spm_json =
        \\{"model":{"vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"\u2581":3,"a":4,"b":5,"c":6,"h":7,"i":8,"e":9,"l":10,"o":11,"aa":12,"aaa":13,"aaaa":14,"ab":15,"abab":16,"he":17,"ll":18,"hello":19,"hel":20,"hell":21,"\u2581a":22,"\u2581hello":23,"<0xC3>":24,"<0xA9>":25,"<0xE2>":26,"<0x82>":27,"<0xAC>":28,"<0x0A>":29},"merges":[["a","a"],["aa","a"],["aa","aa"],["a","b"],["ab","ab"],["h","e"],["he","l"],["hel","l"],["hell","o"],["\u2581","hello"],["\u2581","a"]]},"added_tokens":[{"id":1,"content":"<eos>","special":true},{"id":2,"content":"<bos>","special":true}]}
    ;
    const sblobs = try Tokenizer.hfJsonToSpmBlobs(a, spm_json);
    defer a.free(sblobs.vocab_blob);
    defer a.free(sblobs.merges_blob);
    var spm = try Tokenizer.loadFromBlobsGemmaSpm(a, 2, 1, sblobs.vocab_blob, sblobs.merges_blob);
    defer spm.deinit();

    // Check bit-exact vs naive on mixed ASCII + Unicode + repeated runs
    const sample = " hello aaaaa aaaaaaaaaaaaaaa ababababab caf\xc3\xa9 \xe2\x82\xac aaaaaaaaaaaaaaaa\n";
    var init_syms: std.ArrayList(u32) = .empty;
    defer init_syms.deinit(a);
    {
        const sp_id = spm.piece_to_id.get("\xe2\x96\x81").?;
        var i: usize = 0;
        while (i < sample.len) {
            if (sample[i] == ' ') {
                try init_syms.append(a, sp_id);
                i += 1;
                continue;
            }
            const cp_len = std.unicode.utf8ByteSequenceLength(sample[i]) catch 1;
            const end = @min(i + cp_len, sample.len);
            const slice = sample[i..end];
            if (spm.piece_to_id.get(slice)) |tid| {
                try init_syms.append(a, tid);
            } else {
                for (slice) |b| try init_syms.append(a, spm.byte_token_id[b]);
            }
            i = end;
        }
    }
    const spm_ref = try naiveBpeReference(a, init_syms.items, &spm.spm_merges);
    defer a.free(spm_ref);
    const spm_got = try spm.encodeGemmaSpm(sample, false);
    defer a.free(spm_got);
    try std.testing.expectEqualSlices(u32, spm_ref, spm_got);

    // 3. Large 32 KB SPM + ByteLevel BPE stress test (must complete in milliseconds and round-trip cleanly)
    const big32k = try a.alloc(u8, 32 * 1024);
    defer a.free(big32k);
    {
        var p: usize = 0;
        while (p < big32k.len) {
            const take = @min(sample.len, big32k.len - p);
            @memcpy(big32k[p .. p + take], sample[0..take]);
            p += take;
        }
    }
    const big_spm = try spm.encodeGemmaSpm(big32k, false);
    defer a.free(big_spm);
    try std.testing.expect(big_spm.len > 0 and big_spm.len < big32k.len);

    // ByteLevel BPE with pre-stored merged_id on both small chunks and >16-byte chunks
    const bpe_json =
        \\{"model":{"vocab":{"a":0,"b":1,"c":2,"h":3,"e":4,"l":5,"o":6,"\u0120":7,"\u010a":8,"aa":9,"aaa":10,"aaaa":11,"ab":12,"abab":13,"he":14,"hel":15,"hell":16,"hello":17,"\u0120hello":18,"\u0120a":19},"merges":["a a","aa a","aa aa","a b","ab ab","h e","he l","hel l","hell o","\u0120 hello","\u0120 a"]},"added_tokens":[]}
    ;
    const bblobs = try Tokenizer.hfJsonToBlobs(a, bpe_json);
    defer a.free(bblobs.vocab_blob);
    defer a.free(bblobs.merges_blob);
    var bpe = try Tokenizer.loadFromBlobs(a, 0, 1, bblobs.vocab_blob, bblobs.merges_blob);
    defer bpe.deinit();

    const long_word = "aaaaaaaaaaaaaaaaaaaaaaaabababababababhellohello";
    var bpe_got: std.ArrayList(u32) = .empty;
    defer bpe_got.deinit(a);
    try bpe.encodeText(long_word, &bpe_got);

    var bpe_init: std.ArrayList(u32) = .empty;
    defer bpe_init.deinit(a);
    for (long_word) |ch| try bpe_init.append(a, bpe.byte_token_id[ch]);
    const bpe_ref = try naiveBpeReference(a, bpe_init.items, &bpe.merges);
    defer a.free(bpe_ref);
    try std.testing.expectEqualSlices(u32, bpe_ref, bpe_got.items);

    // 32 KB continuous long chunk through encodeText
    const big_bpe_in = try a.alloc(u8, 32 * 1024);
    defer a.free(big_bpe_in);
    {
        var p: usize = 0;
        while (p < big_bpe_in.len) {
            const take = @min(long_word.len, big_bpe_in.len - p);
            @memcpy(big_bpe_in[p .. p + take], long_word[0..take]);
            p += take;
        }
    }
    bpe_got.clearRetainingCapacity();
    try bpe.encodeText(big_bpe_in, &bpe_got);
    try std.testing.expect(bpe_got.items.len > 0 and bpe_got.items.len < big_bpe_in.len);
}
