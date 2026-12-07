//! Clean-room pure-Zig ByteLevel BPE tokenizer loaded directly from GGUF metadata.
//! Supports Qwen2 / Qwen3 / Qwen4 GPT-2 byte-level BPE (tokens + merges + special tokens).

const std = @import("std");
const gguf = @import("gguf.zig");

fn packPair(a: u32, b: u32) u64 {
    return (@as(u64, a) << 32) | @as(u64, b);
}

pub const Tokenizer = struct {
    a: std.mem.Allocator,
    vocab_size: usize,
    bos_id: u32,
    eos_id: u32,
    im_start_id: ?u32 = null,
    im_end_id: ?u32 = null,
    is_spm: bool = false,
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

    /// Load ByteLevel BPE or Gemma 4 SPM-BPE tokenizer directly from embedded `.xdna` v1 `tok.vocab` + `tok.merges` blobs!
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

        // Quick scan of first 256 tokens to detect Gemma 4 SPM-BPE (`<|turn>`, `<turn|>`)
        var p_scan: usize = 4;
        var is_g4 = false;
        for (0..@min(n_tok, 256)) |_| {
            if (p_scan + 3 > vocab_blob.len) break;
            const plen: usize = std.mem.readInt(u16, vocab_blob[p_scan + 1 ..][0..2], .little);
            p_scan += 3;
            if (p_scan + plen > vocab_blob.len) break;
            const piece = vocab_blob[p_scan .. p_scan + plen];
            p_scan += plen;
            if (std.mem.eql(u8, piece, "<|turn>")) {
                is_g4 = true;
                break;
            }
        }
        self.is_spm = is_g4;
        if (is_g4) {
            self.id_to_piece = try a.alloc([]u8, n_tok);
            for (self.id_to_piece) |*slot| slot.* = &.{};
        }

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
            if (is_g4) {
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

        if (!is_g4) {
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

    /// Exact Qwen3.5 / GPT-4 (`LLAMA_VOCAB_PRE_TYPE_QWEN35`) regex chunker:
    /// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
    pub fn qwen35NextChunk(text: []const u8, start: usize) usize {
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

        // 3. \p{N} (single digit)
        if (std.ascii.isDigit(c)) {
            return pos + 1;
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

    /// Encode plain text (no special tags) via byte-level BPE over exact Qwen3.5 pre-tokenizer chunks.
    pub fn encodeText(self: *const Tokenizer, text: []const u8, out: *std.ArrayList(u32)) !void {
        var pos: usize = 0;
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(self.a);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.a);

        while (pos < text.len) {
            const start = pos;
            pos = qwen35NextChunk(text, start);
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
        }
        return ids.toOwnedSlice(self.a);
    }

    /// Encode plain text using Gemma 4 SPM-BPE (`[^\n]+|[\n]+`, space -> `▁`, raw UTF-8 + `<0xXX>` fallback).
    pub fn encodeSpmText(self: *const Tokenizer, text: []const u8, out: *std.ArrayList(u32)) !void {
        var pos: usize = 0;
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(self.a);
        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(self.a);
        var mkey: std.ArrayList(u8) = .empty;
        defer mkey.deinit(self.a);

        while (pos < text.len) {
            const start = pos;
            if (text[pos] == '\n') {
                while (pos < text.len and text[pos] == '\n') : (pos += 1) {}
                const run = text[start..pos];
                if (self.piece_to_id.get(run)) |tid| {
                    try out.append(self.a, tid);
                    continue;
                }
            } else {
                while (pos < text.len and text[pos] != '\n') : (pos += 1) {}
            }
            const chunk = text[start..pos];

            // Escape ASCII spaces to `▁` (\xE2\x96\x81)
            norm.clearRetainingCapacity();
            for (chunk) |ch| {
                if (ch == ' ') {
                    try norm.appendSlice(self.a, "\xE2\x96\x81");
                } else {
                    try norm.append(self.a, ch);
                }
            }

            // Split normalized chunk into initial UTF-8 codepoint tokens (with <0xXX> fallback)
            syms.clearRetainingCapacity();
            var i: usize = 0;
            while (i < norm.items.len) {
                const clen = std.unicode.utf8ByteSequenceLength(norm.items[i]) catch 1;
                const end = @min(i + clen, norm.items.len);
                const cp_slice = norm.items[i..end];
                if (self.piece_to_id.get(cp_slice)) |tid| {
                    try syms.append(self.a, tid);
                } else {
                    for (cp_slice) |b| try syms.append(self.a, self.byte_token_id[b]);
                }
                i = end;
            }

            // Greedy BPE merges by lowest merge rank
            while (syms.items.len >= 2) {
                var best_rank: u32 = std.math.maxInt(u32);
                var best_idx: usize = std.math.maxInt(usize);
                for (0..syms.items.len - 1) |k| {
                    if (self.merges.get(packPair(syms.items[k], syms.items[k + 1]))) |r| {
                        if (r < best_rank) {
                            best_rank = r;
                            best_idx = k;
                        }
                    }
                }
                if (best_idx == std.math.maxInt(usize)) break;
                mkey.clearRetainingCapacity();
                try mkey.appendSlice(self.a, self.id_to_piece[syms.items[best_idx]]);
                try mkey.appendSlice(self.a, self.id_to_piece[syms.items[best_idx + 1]]);
                const merged = self.piece_to_id.get(mkey.items) orelse break;
                syms.items[best_idx] = merged;
                _ = syms.orderedRemove(best_idx + 1);
            }
            try out.appendSlice(self.a, syms.items);
        }
    }

    /// Encode text supporting embedded Gemma 4 special tokens (e.g. `<|tool>`, `<tool|>`, `<|"|>`).
    pub fn encodeSpmWithSpecials(self: *const Tokenizer, text: []const u8, out: *std.ArrayList(u32)) !void {
        const specials = [_][]const u8{
            "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
            "<|tool_response>", "<tool_response|>", "<|\"|>", "<|think|>",
            "<|channel>", "<channel|>", "<|turn>", "<turn|>",
        };
        var pos: usize = 0;
        while (pos < text.len) {
            var next_sp: ?usize = null;
            var next_sp_len: usize = 0;
            var next_sp_id: u32 = 0;
            for (specials) |sp| {
                if (std.mem.indexOfPos(u8, text, pos, sp)) |idx| {
                    if (next_sp == null or idx < next_sp.?) {
                        if (self.piece_to_id.get(sp)) |tid| {
                            next_sp = idx;
                            next_sp_len = sp.len;
                            next_sp_id = tid;
                        }
                    }
                }
            }
            if (next_sp) |sp_pos| {
                if (sp_pos > pos) try self.encodeSpmText(text[pos..sp_pos], out);
                try out.append(self.a, next_sp_id);
                pos = sp_pos + next_sp_len;
            } else {
                try self.encodeSpmText(text[pos..], out);
                break;
            }
        }
    }

    /// Encode a multi-turn conversation using Google's canonical Gemma 4 chat template!
    /// Matches `llama-server.exe --reasoning off` when `no_think == true`.
    pub fn encodeSpmMessages(self: *const Tokenizer, messages: []const ChatMessage, no_think: bool) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(self.a);
        const ts = self.turn_start_id orelse 105;
        const te = self.turn_end_id orelse 106;
        const cs = self.channel_start_id orelse 100;
        const ce = self.channel_end_id orelse 101;

        try ids.append(self.a, self.bos_id);
        for (messages) |msg| {
            try ids.append(self.a, ts);
            if (std.mem.eql(u8, msg.role, "system") or std.mem.eql(u8, msg.role, "developer")) {
                try self.encodeSpmText("system\n", &ids);
                if (!no_think) {
                    if (self.think_id) |tid| {
                        try ids.append(self.a, tid);
                        try self.encodeSpmText("\n", &ids);
                    }
                }
                try self.encodeSpmWithSpecials(std.mem.trim(u8, msg.content, " \t\r\n"), &ids);
            } else if (std.mem.eql(u8, msg.role, "assistant") or std.mem.eql(u8, msg.role, "model")) {
                try self.encodeSpmText("model\n", &ids);
                try self.encodeSpmWithSpecials(msg.content, &ids);
            } else if (std.mem.eql(u8, msg.role, "tool")) {
                try self.encodeSpmText("user\n", &ids);
                try self.encodeSpmWithSpecials(msg.content, &ids);
            } else {
                try self.encodeSpmText("user\n", &ids);
                try self.encodeSpmWithSpecials(std.mem.trim(u8, msg.content, " \t\r\n"), &ids);
            }
            try ids.append(self.a, te);
            try self.encodeSpmText("\n", &ids);
        }
        try ids.append(self.a, ts);
        try self.encodeSpmText("model\n", &ids);
        if (no_think) {
            try ids.append(self.a, cs);
            try self.encodeSpmText("thought\n", &ids);
            try ids.append(self.a, ce);
        }
        return ids.toOwnedSlice(self.a);
    }

    pub fn encodeSpmChat(self: *const Tokenizer, prompt: []const u8, no_think: bool) ![]u32 {
        const msgs = [1]ChatMessage{.{ .role = "user", .content = prompt }};
        return self.encodeSpmMessages(&msgs, no_think);
    }

    /// Encode a single-turn Qwen chat prompt:
    /// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`
    /// Optionally appends `<think>\n\n</think>\n\n` when `no_think` is true (Qwen3 fast direct mode).
    pub fn encodeQwenChat(self: *const Tokenizer, prompt: []const u8, no_think: bool) ![]u32 {
        const msgs = [1]ChatMessage{.{ .role = "user", .content = prompt }};
        return self.encodeQwenMessages(&msgs, no_think);
    }
};

test "qwen35NextChunk matches llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35 on JSON and contractions" {
    const sample = "{\"description\":\"enter_long\",\"option_id\":\"enter_long\"}";
    const expected = [_][]const u8{
        "{\"", "description", "\":\"", "enter", "_long", "\",\"", "option", "_id", "\":\"", "enter", "_long", "\"}",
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
