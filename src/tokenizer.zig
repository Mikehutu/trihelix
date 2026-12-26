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
    merges: std.AutoHashMapUnmanaged(u64, u32) = .empty,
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
            for (merges_arr, 0..) |line, rank| {
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                const lid = self.piece_to_id.get(line[0..sp]) orelse continue;
                const rid = self.piece_to_id.get(line[sp + 1 ..]) orelse continue;
                const key = packPair(lid, rid);
                if (!self.merges.contains(key)) {
                    try self.merges.put(a, key, @intCast(rank));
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
            for (0..n_merges) |rank| {
                if (mp + 2 > merges_blob.len) break;
                const mlen: usize = std.mem.readInt(u16, merges_blob[mp..][0..2], .little);
                mp += 2;
                if (mp + mlen > merges_blob.len) break;
                const line = merges_blob[mp .. mp + mlen];
                mp += mlen;
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                const lid = self.piece_to_id.get(line[0..sp]) orelse continue;
                const rid = self.piece_to_id.get(line[sp + 1 ..]) orelse continue;
                const key = packPair(lid, rid);
                if (!self.merges.contains(key)) {
                    try self.merges.put(a, key, @intCast(rank));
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

    fn encodeGemmaSpmPlain(self: *const Tokenizer, plain: []const u8, out: *std.ArrayList(u32)) !void {
        if (plain.len == 0) return;
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(self.a);

        var i: usize = 0;
        while (i < plain.len) {
            if (plain[i] == ' ') {
                const sid = self.piece_to_id.get("\xe2\x96\x81") orelse self.byte_token_id[' '];
                try syms.append(self.a, sid);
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

        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: usize = std.math.maxInt(usize);
            var best_mid: u32 = 0;
            for (0..syms.items.len - 1) |idx| {
                if (self.spm_merges.get(packPair(syms.items[idx], syms.items[idx + 1]))) |m| {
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

        try out.appendSlice(self.a, syms.items);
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
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.a);

        while (pos < text.len) {
            const start = pos;
            pos = pretokNextChunk(text, start, self.digit_group_3);
            const chunk = text[start..pos];
            syms.clearRetainingCapacity();
            for (chunk) |b| try syms.append(self.a, self.byte_token_id[b]);

            // Iterative greedy BPE merge by lowest rank
            while (syms.items.len >= 2) {
                var best_rank: u32 = std.math.maxInt(u32);
                var best_idx: usize = std.math.maxInt(usize);
                for (0..syms.items.len - 1) |i| {
                    if (self.merges.get(packPair(syms.items[i], syms.items[i + 1]))) |r| {
                        if (r < best_rank) {
                            best_rank = r;
                            best_idx = i;
                        }
                    }
                }
                if (best_idx == std.math.maxInt(usize)) break;
                // Find merged piece id by concatenating byte-level piece strings
                buf.clearRetainingCapacity();
                const b0 = self.id_to_bytes[syms.items[best_idx]];
                const b1 = self.id_to_bytes[syms.items[best_idx + 1]];
                for (b0) |ch| try buf.appendSlice(self.a, self.byte_to_cp_utf8[ch][0..self.byte_to_cp_len[ch]]);
                for (b1) |ch| try buf.appendSlice(self.a, self.byte_to_cp_utf8[ch][0..self.byte_to_cp_len[ch]]);
                const merged = self.piece_to_id.get(buf.items) orelse break;
                syms.items[best_idx] = merged;
                _ = syms.orderedRemove(best_idx + 1);
            }
            try out.appendSlice(self.a, syms.items);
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
