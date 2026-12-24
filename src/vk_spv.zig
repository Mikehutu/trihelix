//! Pure-Zig SPIR-V 1.6 emitter for AMD RDNA 3.5 (Radeon 890M) 16x16x16 WMMA compute kernels.
//!
//! Zero external SDKs / compilers (`glslc`, `shaderc`, Vulkan SDK not required).
//! Directly consumes `trihelix`'s native memory layouts over `PhysicalStorageBuffer64`:
//!   1. `emitIronInt4Wmma`: IRON midpoint-8 INT4 + per-32 BF16 scales (`mi` in {4, 8, 32})
//!   2. `emitQ8PlanarWmma`: 64B-aligned Planar `Q8_BF16` (`w ^ 0x80` + per-32 BF16 scales)
//!
//! Both kernels tile `BM=64, BN=64, BK=32` across 128 threads (4 Wave32 subgroups) using
//! `VK_KHR_cooperative_matrix` (`OpCooperativeMatrixMulAddKHR` FP16 x FP16 -> FP32) with
//! bounds-checked epilogue supporting arbitrary `N >= 1` and `M % 16 == 0`, `K % 32 == 0`.

const std = @import("std");

// Official SPIR-V 1.6 & SPV_KHR_cooperative_matrix constants
const SPV_MAGIC: u32 = 0x07230203;
const SPV_VERSION_1_6: u32 = 0x00010600;

pub const Op = struct {
    pub const Extension: u16 = 10;
    pub const ExtInstImport: u16 = 11;
    pub const ExtInst: u16 = 12;
    pub const MemoryModel: u16 = 14;
    pub const EntryPoint: u16 = 15;
    pub const ExecutionMode: u16 = 16;
    pub const Capability: u16 = 17;
    pub const TypeVoid: u16 = 19;
    pub const TypeBool: u16 = 20;
    pub const TypeInt: u16 = 21;
    pub const TypeFloat: u16 = 22;
    pub const TypeVector: u16 = 23;
    pub const TypeArray: u16 = 28;
    pub const TypeRuntimeArray: u16 = 29;
    pub const TypeStruct: u16 = 30;
    pub const TypePointer: u16 = 32;
    pub const TypeFunction: u16 = 33;
    pub const Constant: u16 = 43;
    pub const ConstantNull: u16 = 46;
    pub const Function: u16 = 54;
    pub const FunctionEnd: u16 = 56;
    pub const Variable: u16 = 59;
    pub const Load: u16 = 61;
    pub const Store: u16 = 62;
    pub const AccessChain: u16 = 65;
    pub const Decorate: u16 = 71;
    pub const MemberDecorate: u16 = 72;
    pub const CompositeExtract: u16 = 81;
    pub const CompositeInsert: u16 = 82;
    pub const ConvertSToF: u16 = 111;
    pub const ConvertUToF: u16 = 112;
    pub const UConvert: u16 = 113;
    pub const FConvert: u16 = 115;
    pub const ConvertUToPtr: u16 = 120;
    pub const Bitcast: u16 = 124;
    pub const FNegate: u16 = 127;
    pub const IAdd: u16 = 128;
    pub const FAdd: u16 = 129;
    pub const ISub: u16 = 130;
    pub const FSub: u16 = 131;
    pub const IMul: u16 = 132;
    pub const FMul: u16 = 133;
    pub const UDiv: u16 = 134;
    pub const FDiv: u16 = 136;
    pub const UMod: u16 = 137;
    pub const LogicalAnd: u16 = 167;
    pub const Select: u16 = 169;
    pub const IEqual: u16 = 170;
    pub const INotEqual: u16 = 171;
    pub const UGreaterThanEqual: u16 = 172;
    pub const SGreaterThanEqual: u16 = 175;
    pub const ULessThan: u16 = 176;
    pub const SLessThan: u16 = 177;
    pub const ULessThanEqual: u16 = 178;
    pub const FOrdGreaterThan: u16 = 186;
    pub const ShiftRightLogical: u16 = 194;
    pub const ShiftLeftLogical: u16 = 196;
    pub const BitwiseAnd: u16 = 199;
    pub const BitwiseXor: u16 = 200;
    pub const BitFieldSExtract: u16 = 202;
    pub const ControlBarrier: u16 = 224;
    pub const Phi: u16 = 245;
    pub const LoopMerge: u16 = 246;
    pub const SelectionMerge: u16 = 247;
    pub const Label: u16 = 248;
    pub const Branch: u16 = 249;
    pub const BranchConditional: u16 = 250;
    pub const Return: u16 = 253;
    pub const TypeCooperativeMatrixKHR: u16 = 4456;
    pub const CooperativeMatrixLoadKHR: u16 = 4457;
    pub const CooperativeMatrixStoreKHR: u16 = 4458;
    pub const CooperativeMatrixMulAddKHR: u16 = 4459;
};

pub const Cap = struct {
    pub const Shader: u32 = 1;
    pub const Float16: u32 = 9;
    pub const Int64: u32 = 11;
    pub const Int16: u32 = 22;
    pub const Int8: u32 = 39;
    pub const StorageBuffer16BitAccess: u32 = 4433;
    pub const StorageBuffer8BitAccess: u32 = 4448;
    pub const VulkanMemoryModel: u32 = 5345;
    pub const PhysicalStorageBufferAddresses: u32 = 5347;
    pub const CooperativeMatrixKHR: u32 = 6022;
};

pub const SC = struct {
    pub const Input: u32 = 1;
    pub const Workgroup: u32 = 4;
    pub const PushConstant: u32 = 9;
    pub const PhysicalStorageBuffer: u32 = 5349;
};

pub const Dec = struct {
    pub const Block: u32 = 2;
    pub const ArrayStride: u32 = 6;
    pub const BuiltIn: u32 = 11;
    pub const Offset: u32 = 35;
};

pub const BI = struct {
    pub const WorkgroupId: u32 = 26;
    pub const GlobalInvocationId: u32 = 28;
    pub const LocalInvocationIndex: u32 = 29;
};

pub const GLSL = struct {
    pub const Sin: u32 = 13;
    pub const Cos: u32 = 14;
    pub const Exp: u32 = 27;
    pub const Exp2: u32 = 29;
    pub const Sqrt: u32 = 31;
    pub const InverseSqrt: u32 = 32;
    pub const UMin: u32 = 38;
    pub const FMax: u32 = 40;
    pub const FClamp: u32 = 43;
};

pub const SpvBuilder = struct {
    a: std.mem.Allocator,
    next_id: u32 = 1,
    caps: std.ArrayList(u32) = .empty,
    exts: std.ArrayList(u32) = .empty,
    ext_inst: std.ArrayList(u32) = .empty,
    mem: std.ArrayList(u32) = .empty,
    entry: std.ArrayList(u32) = .empty,
    modes: std.ArrayList(u32) = .empty,
    decor: std.ArrayList(u32) = .empty,
    types: std.ArrayList(u32) = .empty,
    body: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *SpvBuilder) void {
        self.caps.deinit(self.a);
        self.exts.deinit(self.a);
        self.ext_inst.deinit(self.a);
        self.mem.deinit(self.a);
        self.entry.deinit(self.a);
        self.modes.deinit(self.a);
        self.decor.deinit(self.a);
        self.types.deinit(self.a);
        self.body.deinit(self.a);
    }

    pub fn id(self: *SpvBuilder) u32 {
        const v = self.next_id;
        self.next_id += 1;
        return v;
    }

    pub fn emit(self: *SpvBuilder, list: *std.ArrayList(u32), op: u16, words: []const u32) !void {
        const wc: u32 = @intCast(words.len + 1);
        try list.append(self.a, (wc << 16) | @as(u32, op));
        try list.appendSlice(self.a, words);
    }

    pub fn emitStr(self: *SpvBuilder, list: *std.ArrayList(u32), op: u16, prefix: []const u32, s: []const u8, suffix: []const u32) !void {
        const str_words = (s.len + 4) / 4;
        const wc: u32 = @intCast(1 + prefix.len + str_words + suffix.len);
        try list.append(self.a, (wc << 16) | @as(u32, op));
        try list.appendSlice(self.a, prefix);
        for (0..str_words) |wi| {
            var w: u32 = 0;
            for (0..4) |bi| {
                const idx = wi * 4 + bi;
                if (idx < s.len) w |= @as(u32, s[idx]) << @intCast(bi * 8);
            }
            try list.append(self.a, w);
        }
        try list.appendSlice(self.a, suffix);
    }

    pub fn finalize(self: *SpvBuilder) ![]u32 {
        const total = 5 + self.caps.items.len + self.exts.items.len + self.ext_inst.items.len + self.mem.items.len +
            self.entry.items.len + self.modes.items.len + self.decor.items.len +
            self.types.items.len + self.body.items.len;
        var out = try self.a.alloc(u32, total);
        var p: usize = 0;
        out[0] = SPV_MAGIC;
        out[1] = SPV_VERSION_1_6;
        out[2] = 0;
        out[3] = self.next_id;
        out[4] = 0;
        p = 5;
        inline for (.{ self.caps, self.exts, self.ext_inst, self.mem, self.entry, self.modes, self.decor, self.types, self.body }) |sec| {
            @memcpy(out[p .. p + sec.items.len], sec.items);
            p += sec.items.len;
        }
        return out;
    }

    // Convenience body instruction helpers
    pub fn iadd(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.IAdd, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn isub(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ISub, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn imul(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.IMul, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn udiv(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.UDiv, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn umod(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.UMod, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn shr(self: *SpvBuilder, ty: u32, a_id: u32, s_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ShiftRightLogical, &.{ ty, r, a_id, s_id });
        return r;
    }
    pub fn shl(self: *SpvBuilder, ty: u32, a_id: u32, s_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ShiftLeftLogical, &.{ ty, r, a_id, s_id });
        return r;
    }
    pub fn band(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.BitwiseAnd, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn bxor(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.BitwiseXor, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn ieq(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.IEqual, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn ine(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.INotEqual, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn ult(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ULessThan, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn slt(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.SLessThan, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn sge(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.SGreaterThanEqual, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn ule(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ULessThanEqual, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn fgt(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.FOrdGreaterThan, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn select(self: *SpvBuilder, ty: u32, cond: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.Select, &.{ ty, r, cond, a_id, b_id });
        return r;
    }
    pub fn land(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.LogicalAnd, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn fadd(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.FAdd, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn fsub(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.FSub, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn fmul(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.FMul, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn fdiv(self: *SpvBuilder, ty: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.FDiv, &.{ ty, r, a_id, b_id });
        return r;
    }
    pub fn fneg(self: *SpvBuilder, ty: u32, a_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.FNegate, &.{ ty, r, a_id });
        return r;
    }
    pub fn uge(self: *SpvBuilder, t_bool: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.UGreaterThanEqual, &.{ t_bool, r, a_id, b_id });
        return r;
    }
    pub fn s2f(self: *SpvBuilder, ty: u32, a_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ConvertSToF, &.{ ty, r, a_id });
        return r;
    }
    pub fn u2f(self: *SpvBuilder, ty: u32, a_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ConvertUToF, &.{ ty, r, a_id });
        return r;
    }
    pub fn bfsextract(self: *SpvBuilder, ty: u32, base: u32, offset: u32, count: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.BitFieldSExtract, &.{ ty, r, base, offset, count });
        return r;
    }
    pub fn ext1(self: *SpvBuilder, ty: u32, ext_id: u32, op_id: u32, a_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ExtInst, &.{ ty, r, ext_id, op_id, a_id });
        return r;
    }
    pub fn ext2(self: *SpvBuilder, ty: u32, ext_id: u32, op_id: u32, a_id: u32, b_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ExtInst, &.{ ty, r, ext_id, op_id, a_id, b_id });
        return r;
    }
    pub fn ext3(self: *SpvBuilder, ty: u32, ext_id: u32, op_id: u32, a_id: u32, b_id: u32, c_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.ExtInst, &.{ ty, r, ext_id, op_id, a_id, b_id, c_id });
        return r;
    }
    pub fn uconv(self: *SpvBuilder, ty: u32, a_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.UConvert, &.{ ty, r, a_id });
        return r;
    }
    pub fn fconv(self: *SpvBuilder, ty: u32, a_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.FConvert, &.{ ty, r, a_id });
        return r;
    }
    pub fn bitcast(self: *SpvBuilder, ty: u32, a_id: u32) !u32 {
        const r = self.id();
        try self.emit(&self.body, Op.Bitcast, &.{ ty, r, a_id });
        return r;
    }
};

/// Shared push-constant layout (64 bytes, C ABI extern struct):
///   offset  0: w_addr   (u64)  - IRON INT4 or Planar Q8_BF16 GPU address
///   offset  8: x_addr   (u64)  - X[N, K] f16 row-major GPU address
///   offset 16: y_addr   (u64)  - Y[N, y_stride] f32 row-major GPU address
///   offset 24: M        (u32)  - output columns (rows of W, multiple of 16)
///   offset 28: N        (u32)  - batch tokens (arbitrary >= 1)
///   offset 32: K        (u32)  - inner dim (multiple of 32)
///   offset 36: param    (u32)  - IRON: `m_input` (4/8/32); Planar Q8: `n_rows_total`
///   offset 40: y_stride (u32)  - stride of Y in f32 elements (>= M)
///   offset 44: m_off    (u32)  - starting row offset in W (0 for full matrix)
pub const WmmaPushConstants = extern struct {
    w_addr: u64,
    x_addr: u64,
    y_addr: u64,
    M: u32,
    N: u32,
    K: u32,
    param: u32,
    y_stride: u32,
    m_off: u32,
};

pub const WeightKind = enum {
    iron_int4,
    q8_planar,
    q4_planar,
};

/// Emit a SPIR-V 1.6 16x16x16 RDNA 3.5 WMMA GEMM compute shader (`BM=64, BN=64, BK=32`, 128 threads = 4 Wave32).
pub fn emitWmmaGemm(allocator: std.mem.Allocator, kind: WeightKind) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    // Capabilities & extensions
    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int8});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer8BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.caps, Op.Capability, &.{Cap.CooperativeMatrixKHR});

    try b.emitStr(&b.exts, Op.Extension, &.{}, "SPV_KHR_cooperative_matrix", &.{});

    // MemoryModel PhysicalStorageBuffer64(5348) Vulkan(3)
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    // Scalar & vector types
    const t_void = b.id();
    const t_bool = b.id();
    const t_u16 = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_v2f16 = b.id();
    const t_fn = b.id();

    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u16, 16, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v2f16, t_f16, 2 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    // Useful u32 constants
    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_6 = b.id();
    const c_7 = b.id();
    const c_8 = b.id();
    const c_15 = b.id();
    const c_16 = b.id();
    const c_24 = b.id();
    const c_31 = b.id();
    const c_32 = b.id();
    const c_40 = b.id();
    const c_64 = b.id();
    const c_255 = b.id();
    const c_256 = b.id();
    const c_640 = b.id();
    const c_1024 = b.id();
    const c_2560 = b.id();
    const c_barrier_sem = b.id(); // AcquireRelease(0x8) | WorkgroupMemory(0x100) = 0x108
    const c_f32_mid = b.id(); // 8.0 for IRON INT4, 128.0 for Planar Q8
    const c_f16_zero = b.id();

    const const_pairs = [_][2]u32{
        .{ c_0, 0 },     .{ c_1, 1 },     .{ c_2, 2 },     .{ c_3, 3 },
        .{ c_4, 4 },     .{ c_5, 5 },     .{ c_6, 6 },     .{ c_7, 7 },
        .{ c_8, 8 },     .{ c_15, 15 },   .{ c_16, 16 },   .{ c_24, 24 },
        .{ c_31, 31 },   .{ c_32, 32 },   .{ c_40, 40 },   .{ c_64, 64 },
        .{ c_255, 255 }, .{ c_256, 256 }, .{ c_640, 640 }, .{ c_1024, 1024 },
        .{ c_2560, 2560 }, .{ c_barrier_sem, 0x108 },
    };
    for (const_pairs) |cp| try b.emit(&b.types, Op.Constant, &.{ t_u32, cp[0], cp[1] });
    const mid_f32: f32 = if (kind == .q8_planar) 128.0 else 8.0;
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_mid, @bitCast(mid_f32) });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_f16, c_f16_zero });

    // Cooperative Matrix types (Scope=Subgroup(3), 16x16)
    const t_matA = b.id();
    const t_matB = b.id();
    const t_matC = b.id();
    const c_matC_zero = b.id();
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matA, t_f16, c_3, c_16, c_16, c_0 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matB, t_f16, c_3, c_16, c_16, c_1 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matC, t_f32, c_3, c_16, c_16, c_2 });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_matC, c_matC_zero });

    // PhysicalStorageBuffer runtime-array block structs for u32, u16, f32
    const t_r_u32 = b.id();
    const t_s_u32 = b.id();
    const t_p_s_u32 = b.id();
    const t_p_u32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u32, t_r_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u32, SC.PhysicalStorageBuffer, t_s_u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u32, SC.PhysicalStorageBuffer, t_u32 });

    const t_r_u16 = b.id();
    const t_s_u16 = b.id();
    const t_p_s_u16 = b.id();
    const t_p_u16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u16, t_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u16, t_r_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u16, SC.PhysicalStorageBuffer, t_s_u16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u16, SC.PhysicalStorageBuffer, t_u16 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    // PushConstant struct matching WmmaPushConstants
    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    const pc_offs = [_]u32{ 0, 8, 16, 24, 28, 32, 36, 40, 44 };
    for (pc_offs, 0..) |off, mi| try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, @intCast(mi), Dec.Offset, off });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    // BuiltIn input variables: WorkgroupId, LocalInvocationIndex
    const t_p_in_v3u32 = b.id();
    const t_p_in_u32 = b.id();
    const v_wgid = b.id();
    const v_tid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_u32, SC.Input, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_wgid, SC.Input });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_u32, v_tid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_wgid, Dec.BuiltIn, BI.WorkgroupId });
    try b.emit(&b.decor, Op.Decorate, &.{ v_tid, Dec.BuiltIn, BI.LocalInvocationIndex });

    // Workgroup (LDS) arrays padded to stride=40 f16 (+16 B/row) to eliminate RDNA 3.5 bank conflicts:
    // lds_W[2560]f16 (5 KB), lds_X[2560]f16 (5 KB), lds_C[1024]f32 (4 KB) -> 14 KB total!
    const t_arr_2560_f16 = b.id();
    const t_p_wg_arr_f16 = b.id();
    const t_p_wg_f16 = b.id();
    const v_lds_w = b.id();
    const v_lds_x = b.id();
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_2560_f16, t_f16, c_2560 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_f16, SC.Workgroup, t_arr_2560_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f16, SC.Workgroup, t_f16 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_f16, v_lds_w, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_f16, v_lds_x, SC.Workgroup });

    const t_arr_1024_f32 = b.id();
    const t_p_wg_arr_f32 = b.id();
    const t_p_wg_f32 = b.id();
    const v_lds_c = b.id();
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_1024_f32, t_f32, c_1024 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_f32, SC.Workgroup, t_arr_1024_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f32, SC.Workgroup, t_f32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_f32, v_lds_c, SC.Workgroup });

    // EntryPoint & LocalSize (128, 1, 1)
    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_wgid, v_tid, v_pc, v_lds_w, v_lds_x, v_lds_c });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 128, 1, 1 });

    // =========================================================================
    // Function body: main()
    // =========================================================================
    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    const lbl_entry = b.id();
    try b.emit(&b.body, Op.Label, &.{lbl_entry});

    // Load push constants
    const loadPcU64 = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, idx_c: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, idx_c });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const w_addr = try loadPcU64(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const x_addr = try loadPcU64(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const y_addr = try loadPcU64(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const M_val = try loadPcU64(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const N_val = try loadPcU64(&b, t_p_pc_u32, t_u32, v_pc, c_4);
    const K_val = try loadPcU64(&b, t_p_pc_u32, t_u32, v_pc, c_5);
    const param_val = try loadPcU64(&b, t_p_pc_u32, t_u32, v_pc, c_6);
    const y_stride = try loadPcU64(&b, t_p_pc_u32, t_u32, v_pc, c_7);
    const m_off = try loadPcU64(&b, t_p_pc_u32, t_u32, v_pc, c_8);

    // Convert GPU addresses to typed PhysicalStorageBuffer pointers
    const p_w_u32_buf = b.id();
    const p_w_u16_buf = b.id();
    const p_x_u32_buf = b.id();
    const p_y_f32_buf = b.id();
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_w_u32_buf, w_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u16, p_w_u16_buf, w_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_x_u32_buf, x_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_y_f32_buf, y_addr });

    // Thread & workgroup coordinates
    const wgid = b.id();
    const tid = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, wgid, v_wgid });
    try b.emit(&b.body, Op.Load, &.{ t_u32, tid, v_tid });
    const wgx = b.id();
    const wgy = b.id();
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgx, wgid, 0 });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgy, wgid, 1 });

    const m0 = try b.shl(t_u32, wgx, c_6); // wgx * 64
    const n0 = try b.shl(t_u32, wgy, c_6); // wgy * 64

    const row64 = try b.shr(t_u32, tid, c_1); // 0..63
    const half2 = try b.band(t_u32, tid, c_1); // 0..1
    const col16 = try b.shl(t_u32, half2, c_4); // 0 or 16
    const lds_row_base = try b.iadd(t_u32, try b.imul(t_u32, row64, c_40), col16); // row64 * 40 + col16

    const gm_load = try b.iadd(t_u32, m0, row64);
    const gm_abs = try b.iadd(t_u32, m_off, gm_load);
    const gm_ok = try b.ult(t_bool, gm_load, M_val);

    const gn_load = try b.iadd(t_u32, n0, row64);
    const gn_ok = try b.ult(t_bool, gn_load, N_val);

    // Precompute W row base offsets outside K loop
    const k_div2 = try b.shr(t_u32, K_val, c_1);
    const k_div32 = try b.shr(t_u32, K_val, c_5);
    const k_div16 = try b.shr(t_u32, K_val, c_4);
    const x_row_u32_base = try b.iadd(t_u32, try b.imul(t_u32, gn_load, k_div2), try b.shl(t_u32, half2, c_3)); // (gn*K + half*16)/2 u32s

    // W addressing precomputation per weight kind
    var w_nib_u32_base: u32 = 0;
    var w_sc_u16_base: u32 = 0;
    if (kind == .iron_int4) {
        // tile_bytes = mi * (K/2 + K/16)
        const ti = try b.udiv(t_u32, gm_abs, param_val);
        const lr = try b.umod(t_u32, gm_abs, param_val);
        const tb = try b.imul(t_u32, param_val, try b.iadd(t_u32, k_div2, k_div16));
        const t_base_b = try b.imul(t_u32, ti, tb);
        const nib_b = try b.iadd(t_u32, t_base_b, try b.iadd(t_u32, try b.imul(t_u32, lr, k_div2), try b.shl(t_u32, half2, c_3)));
        w_nib_u32_base = try b.shr(t_u32, nib_b, c_2); // in u32 words
        const sc_b = try b.iadd(t_u32, t_base_b, try b.imul(t_u32, param_val, k_div2));
        w_sc_u16_base = try b.iadd(t_u32, try b.shr(t_u32, sc_b, c_1), try b.imul(t_u32, lr, k_div32)); // in u16 elems
    } else {
        // Planar Q8_BF16: weights at gm_abs * K (bytes) = (gm_abs * K + half*16) / 4 u32s
        const w_b = try b.iadd(t_u32, try b.imul(t_u32, gm_abs, K_val), col16);
        w_nib_u32_base = try b.shr(t_u32, w_b, c_2);
        // scales at (param_val * K) / 2 + gm_abs * (K/32) u16s
        const sc_off_u16 = try b.imul(t_u32, param_val, k_div2);
        w_sc_u16_base = try b.iadd(t_u32, sc_off_u16, try b.imul(t_u32, gm_abs, k_div32));
    }
    if (kind == .q4_planar) {
        // Split-64 Planar Q4_BF16: nibbles at (gm_abs * (K/2) + col16)/4 u32s; scales at param_val*(K/4) + gm_abs*(K/32) u16s
        const w_b = try b.iadd(t_u32, try b.imul(t_u32, gm_abs, k_div2), col16);
        w_nib_u32_base = try b.shr(t_u32, w_b, c_2);
        const k_div4 = try b.shr(t_u32, K_val, c_2);
        const sc_off_u16 = try b.imul(t_u32, param_val, k_div4);
        w_sc_u16_base = try b.iadd(t_u32, sc_off_u16, try b.imul(t_u32, gm_abs, k_div32));
    }

    // Subgroup coordinates (4 Wave32 subgroups: warp_m = sg & 1, warp_n = sg >> 1)
    const sg = try b.shr(t_u32, tid, c_5);
    const lane = try b.band(t_u32, tid, c_31);
    const warp_m = try b.band(t_u32, sg, c_1);
    const warp_n = try b.shr(t_u32, sg, c_1);
    const wm_row0 = try b.shl(t_u32, warp_m, c_5); // 0 or 32
    const wn_row0 = try b.shl(t_u32, warp_n, c_5); // 0 or 32
    const sg_lds_c_base = try b.shl(t_u32, sg, c_8); // sg * 256

    // Precompute LDS base indices for WMMA A/B loads (kk = 0 and kk = 16, stride = 40 f16)
    const lds_a0_k0 = try b.imul(t_u32, wn_row0, c_40); // (wn_row0 + 0) * 40
    const lds_a1_k0 = try b.iadd(t_u32, lds_a0_k0, c_640); // + 16 * 40
    const lds_a0_k1 = try b.iadd(t_u32, lds_a0_k0, c_16);
    const lds_a1_k1 = try b.iadd(t_u32, lds_a1_k0, c_16);

    const lds_b0_k0 = try b.imul(t_u32, wm_row0, c_40); // (wm_row0 + 0) * 40
    const lds_b1_k0 = try b.iadd(t_u32, lds_b0_k0, c_640); // + 16 * 40
    const lds_b0_k1 = try b.iadd(t_u32, lds_b0_k0, c_16);
    const lds_b1_k1 = try b.iadd(t_u32, lds_b1_k0, c_16);

    // K-loop labels & Phi IDs
    const lbl_loop_hdr = b.id();
    const lbl_loop_body = b.id();
    const lbl_loop_cont = b.id();
    const lbl_loop_exit = b.id();

    const phi_k = b.id();
    const phi_c00 = b.id();
    const phi_c01 = b.id();
    const phi_c10 = b.id();
    const phi_c11 = b.id();

    const next_k = b.id();
    const next_c00 = b.id();
    const next_c01 = b.id();
    const next_c10 = b.id();
    const next_c11 = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_loop_hdr});

    // Loop header
    try b.emit(&b.body, Op.Label, &.{lbl_loop_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_k, c_0, lbl_entry, next_k, lbl_loop_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_matC, phi_c00, c_matC_zero, lbl_entry, next_c00, lbl_loop_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_matC, phi_c01, c_matC_zero, lbl_entry, next_c01, lbl_loop_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_matC, phi_c10, c_matC_zero, lbl_entry, next_c10, lbl_loop_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_matC, phi_c11, c_matC_zero, lbl_entry, next_c11, lbl_loop_cont });

    const k_cond = try b.ult(t_bool, phi_k, K_val);
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_loop_exit, lbl_loop_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ k_cond, lbl_loop_body, lbl_loop_exit });

    // Loop body
    try b.emit(&b.body, Op.Label, &.{lbl_loop_body});

    // --- 1. Load & dequantize W tile [64 x 32] into lds_W ---
    const lbl_w_then = b.id();
    const lbl_w_else = b.id();
    const lbl_w_merge = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_w_merge, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ gm_ok, lbl_w_then, lbl_w_else });

    try b.emit(&b.body, Op.Label, &.{lbl_w_then});
    {
        const k_blk = try b.shr(t_u32, phi_k, c_5);
        const sc_idx = try b.iadd(t_u32, w_sc_u16_base, k_blk);
        const p_sc = b.id();
        const sc_u16 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_u16, p_sc, p_w_u16_buf, c_0, sc_idx });
        try b.emit(&b.body, Op.Load, &.{ t_u16, sc_u16, p_sc, 2, 2 });
        const sc_u32 = try b.uconv(t_u32, sc_u16);
        const sc_bits = try b.shl(t_u32, sc_u32, c_16);
        const sc_f32 = try b.bitcast(t_f32, sc_bits);

        if (kind == .iron_int4) {
            // 2 u32 words = 8 bytes = 16 nibbles
            const w_idx0 = try b.iadd(t_u32, w_nib_u32_base, try b.shr(t_u32, phi_k, c_3)); // k/2 bytes = k/8 u32s
            const w_idx1 = try b.iadd(t_u32, w_idx0, c_1);
            const p_w0 = b.id();
            const p_w1 = b.id();
            const w0 = b.id();
            const w1 = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w0, p_w_u32_buf, c_0, w_idx0 });
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w1, p_w_u32_buf, c_0, w_idx1 });
            try b.emit(&b.body, Op.Load, &.{ t_u32, w0, p_w0, 2, 4 });
            try b.emit(&b.body, Op.Load, &.{ t_u32, w1, p_w1, 2, 4 });

            const shifts = [_]u32{ c_0, c_4, c_8, b.id(), c_16, b.id(), c_24, b.id() };
            // Emit constants 12, 20, 28 into types section
            try b.emit(&b.types, Op.Constant, &.{ t_u32, shifts[3], 12 });
            try b.emit(&b.types, Op.Constant, &.{ t_u32, shifts[5], 20 });
            try b.emit(&b.types, Op.Constant, &.{ t_u32, shifts[7], 28 });

            const words2 = [2]u32{ w0, w1 };
            for (0..2) |wi| {
                for (0..8) |ni| {
                    const elem_j: u32 = @intCast(wi * 8 + ni);
                    const shifted = if (ni == 0) words2[wi] else try b.shr(t_u32, words2[wi], shifts[ni]);
                    const nib = try b.band(t_u32, shifted, c_15);
                    const nf = try b.u2f(t_f32, nib);
                    const centered = try b.fsub(t_f32, nf, c_f32_mid);
                    const scaled = try b.fmul(t_f32, centered, sc_f32);
                    const vf16 = try b.fconv(t_f16, scaled);

                    const j_c = b.id();
                    try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, elem_j });
                    const dst_idx = if (elem_j == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
                    const p_dst = b.id();
                    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
                    try b.emit(&b.body, Op.Store, &.{ p_dst, vf16 });
                }
            }
        } else if (kind == .q4_planar) {
            // Split-64 Planar Q4_BF16: pair_idx = k_blk >> 1, is_hi = k_blk & 1, 4 u32 words = 16 bytes -> 16 nibbles
            const pair_idx = try b.shr(t_u32, k_blk, c_1);
            const is_hi = try b.band(t_u32, k_blk, c_1);
            const nib_shift = try b.shl(t_u32, is_hi, c_2); // 0 or 4
            const w_idx0 = try b.iadd(t_u32, w_nib_u32_base, try b.shl(t_u32, pair_idx, c_3)); // pair_idx * 8 u32s
            const byte_shifts = [4]u32{ c_0, c_8, c_16, c_24 };
            for (0..4) |wi| {
                const wi_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, wi_c, @intCast(wi) });
                const idx_w = if (wi == 0) w_idx0 else try b.iadd(t_u32, w_idx0, wi_c);
                const p_w = b.id();
                const w_val = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w, p_w_u32_buf, c_0, idx_w });
                try b.emit(&b.body, Op.Load, &.{ t_u32, w_val, p_w, 2, 4 });
                for (0..4) |bi| {
                    const elem_j: u32 = @intCast(wi * 4 + bi);
                    const bsh = if (bi == 0) w_val else try b.shr(t_u32, w_val, byte_shifts[bi]);
                    const sh = try b.shr(t_u32, bsh, nib_shift);
                    const nib = try b.band(t_u32, sh, c_15);
                    const nf = try b.u2f(t_f32, nib);
                    const centered = try b.fsub(t_f32, nf, c_f32_mid);
                    const scaled = try b.fmul(t_f32, centered, sc_f32);
                    const vf16 = try b.fconv(t_f16, scaled);

                    const j_c = b.id();
                    try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, elem_j });
                    const dst_idx = if (elem_j == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
                    const p_dst = b.id();
                    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
                    try b.emit(&b.body, Op.Store, &.{ p_dst, vf16 });
                }
            }
        } else {
            // Planar Q8_BF16: 4 u32 words = 16 bytes = 16 u8s
            const w_idx0 = try b.iadd(t_u32, w_nib_u32_base, try b.shr(t_u32, phi_k, c_2)); // k/4 u32s
            const byte_shifts = [4]u32{ c_0, c_8, c_16, c_24 };
            for (0..4) |wi| {
                const wi_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, wi_c, @intCast(wi) });
                const idx_w = if (wi == 0) w_idx0 else try b.iadd(t_u32, w_idx0, wi_c);
                const p_w = b.id();
                const w_val = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w, p_w_u32_buf, c_0, idx_w });
                try b.emit(&b.body, Op.Load, &.{ t_u32, w_val, p_w, 2, 4 });
                for (0..4) |bi| {
                    const elem_j: u32 = @intCast(wi * 4 + bi);
                    const sh = if (bi == 0) w_val else try b.shr(t_u32, w_val, byte_shifts[bi]);
                    const u8v = try b.band(t_u32, sh, c_255);
                    const uf = try b.u2f(t_f32, u8v);
                    const centered = try b.fsub(t_f32, uf, c_f32_mid);
                    const scaled = try b.fmul(t_f32, centered, sc_f32);
                    const vf16 = try b.fconv(t_f16, scaled);

                    const j_c = b.id();
                    try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, elem_j });
                    const dst_idx = if (elem_j == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
                    const p_dst = b.id();
                    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
                    try b.emit(&b.body, Op.Store, &.{ p_dst, vf16 });
                }
            }
        }
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_w_merge});

    try b.emit(&b.body, Op.Label, &.{lbl_w_else});
    for (0..16) |ej| {
        const j_c = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, @intCast(ej) });
        const dst_idx = if (ej == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
        const p_dst = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
        try b.emit(&b.body, Op.Store, &.{ p_dst, c_f16_zero });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_w_merge});
    try b.emit(&b.body, Op.Label, &.{lbl_w_merge});

    // --- 2. Load X tile [64 x 32] f16 into lds_X (8 u32 = 16 f16 per thread) ---
    const lbl_x_then = b.id();
    const lbl_x_else = b.id();
    const lbl_x_merge = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_x_merge, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ gn_ok, lbl_x_then, lbl_x_else });

    try b.emit(&b.body, Op.Label, &.{lbl_x_then});
    {
        const x_idx0 = try b.iadd(t_u32, x_row_u32_base, try b.shr(t_u32, phi_k, c_1)); // k/2 u32s
        for (0..8) |xi| {
            const xi_c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, xi_c, @intCast(xi) });
            const idx_x = if (xi == 0) x_idx0 else try b.iadd(t_u32, x_idx0, xi_c);
            const p_x = b.id();
            const x_u32 = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_x, p_x_u32_buf, c_0, idx_x });
            try b.emit(&b.body, Op.Load, &.{ t_u32, x_u32, p_x, 2, 4 });
            const x_v2 = try b.bitcast(t_v2f16, x_u32);
            const xf0 = b.id();
            const xf1 = b.id();
            try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, xf0, x_v2, 0 });
            try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, xf1, x_v2, 1 });

            const j0_c = b.id();
            const j1_c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, j0_c, @intCast(xi * 2) });
            try b.emit(&b.types, Op.Constant, &.{ t_u32, j1_c, @intCast(xi * 2 + 1) });
            const d0 = if (xi == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j0_c);
            const d1 = try b.iadd(t_u32, lds_row_base, j1_c);
            const pd0 = b.id();
            const pd1 = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd0, v_lds_x, d0 });
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd1, v_lds_x, d1 });
            try b.emit(&b.body, Op.Store, &.{ pd0, xf0 });
            try b.emit(&b.body, Op.Store, &.{ pd1, xf1 });
        }
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_x_merge});

    try b.emit(&b.body, Op.Label, &.{lbl_x_else});
    for (0..16) |ej| {
        const j_c = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, @intCast(ej) });
        const dst_idx = if (ej == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
        const p_dst = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_x, dst_idx });
        try b.emit(&b.body, Op.Store, &.{ p_dst, c_f16_zero });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_x_merge});
    try b.emit(&b.body, Op.Label, &.{lbl_x_merge});

    // Barrier: wait for LDS W and X loads
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // --- 3. Hardware 16x16x16 WMMA (2 K-substeps x 2x2 tiles = 8 WMMAs / subgroup!) ---
    const loadMatA = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_m: u32, lds_v: u32, idx_v: u32, row_maj: u32, stride: u32) !u32 {
            const p = bb.id();
            const m = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, lds_v, idx_v });
            try bb.emit(&bb.body, Op.CooperativeMatrixLoadKHR, &.{ t_m, m, p, row_maj, stride });
            return m;
        }
    }.go;

    // Substep kk = 0
    const a0_0 = try loadMatA(&b, t_p_wg_f16, t_matA, v_lds_x, lds_a0_k0, c_0, c_40);
    const a1_0 = try loadMatA(&b, t_p_wg_f16, t_matA, v_lds_x, lds_a1_k0, c_0, c_40);
    const b0_0 = try loadMatA(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b0_k0, c_1, c_40);
    const b1_0 = try loadMatA(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b1_k0, c_1, c_40);

    const m00 = b.id();
    const m01 = b.id();
    const m10 = b.id();
    const m11 = b.id();
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, m00, a0_0, b0_0, phi_c00 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, m01, a0_0, b1_0, phi_c01 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, m10, a1_0, b0_0, phi_c10 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, m11, a1_0, b1_0, phi_c11 });

    // Substep kk = 16
    const a0_1 = try loadMatA(&b, t_p_wg_f16, t_matA, v_lds_x, lds_a0_k1, c_0, c_40);
    const a1_1 = try loadMatA(&b, t_p_wg_f16, t_matA, v_lds_x, lds_a1_k1, c_0, c_40);
    const b0_1 = try loadMatA(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b0_k1, c_1, c_40);
    const b1_1 = try loadMatA(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b1_k1, c_1, c_40);

    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, next_c00, a0_1, b0_1, m00 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, next_c01, a0_1, b1_1, m01 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, next_c10, a1_1, b0_1, m10 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, next_c11, a1_1, b1_1, m11 });

    // Barrier before next K-iteration overwrites LDS
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    try b.emit(&b.body, Op.Branch, &.{lbl_loop_cont});

    // Loop continue
    try b.emit(&b.body, Op.Label, &.{lbl_loop_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_k, phi_k, c_32 });
    try b.emit(&b.body, Op.Branch, &.{lbl_loop_hdr});

    // =========================================================================
    // Epilogue: store each 16x16 quadrant via per-subgroup lds_C[sg*256] with exact bounds check
    // =========================================================================
    try b.emit(&b.body, Op.Label, &.{lbl_loop_exit});
    const p_sg_c = b.id();
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_sg_c, v_lds_c, sg_lds_c_base });

    const quad_mats = [4]u32{ phi_c00, phi_c01, phi_c10, phi_c11 };
    const quad_rn = [4]u32{ 0, 0, 16, 16 };
    const quad_rm = [4]u32{ 0, 16, 0, 16 };

    const lane_r_base = try b.shr(t_u32, lane, c_4); // 0 or 1 (2 rows per wave step? 32 lanes -> 8 elems each!)
    _ = lane_r_base;
    const lane_c = try b.band(t_u32, lane, c_15); // 0..15
    const lane_r0 = try b.shr(t_u32, lane, c_4); // 0 or 1

    for (0..4) |qi| {
        try b.emit(&b.body, Op.CooperativeMatrixStoreKHR, &.{ p_sg_c, quad_mats[qi], c_0, c_16 });
        try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

        const qn_c = b.id();
        const qm_c = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, qn_c, quad_rn[qi] });
        try b.emit(&b.types, Op.Constant, &.{ t_u32, qm_c, quad_rm[qi] });
        const base_n = try b.iadd(t_u32, try b.iadd(t_u32, n0, wn_row0), qn_c);
        const base_m = try b.iadd(t_u32, try b.iadd(t_u32, m0, wm_row0), qm_c);
        const out_m = try b.iadd(t_u32, base_m, lane_c);
        const m_ok = try b.ult(t_bool, out_m, M_val);

        // 32 lanes cover 16x16 = 256 elements: 8 iterations of 2 rows each (r = lane_r0 + step*2)
        for (0..8) |st| {
            const st_c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, st_c, @intCast(st * 2) });
            const lr_q = if (st == 0) lane_r0 else try b.iadd(t_u32, lane_r0, st_c);
            const out_n = try b.iadd(t_u32, base_n, lr_q);
            const n_ok = try b.ult(t_bool, out_n, N_val);
            const both_ok = try b.land(t_bool, n_ok, m_ok);

            const lbl_st_t = b.id();
            const lbl_st_m = b.id();
            try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_st_m, 0 });
            try b.emit(&b.body, Op.BranchConditional, &.{ both_ok, lbl_st_t, lbl_st_m });
            try b.emit(&b.body, Op.Label, &.{lbl_st_t});
            {
                const c_idx = try b.iadd(t_u32, sg_lds_c_base, try b.iadd(t_u32, try b.shl(t_u32, lr_q, c_4), lane_c));
                const p_lc = b.id();
                const val = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_lc, v_lds_c, c_idx });
                try b.emit(&b.body, Op.Load, &.{ t_f32, val, p_lc });

                const y_idx = try b.iadd(t_u32, try b.imul(t_u32, out_n, y_stride), out_m);
                const p_y = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, p_y, p_y_f32_buf, c_0, y_idx });
                try b.emit(&b.body, Op.Store, &.{ p_y, val, 2, 4 });
            }
            try b.emit(&b.body, Op.Branch, &.{lbl_st_m});
            try b.emit(&b.body, Op.Label, &.{lbl_st_m});
        }
        if (qi < 3) try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    }

    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});

    return b.finalize();
}

/// Emit a narrow-batch SPIR-V 1.6 16x16x16 RDNA 3.5 WMMA GEMM (`BM=64, BN=16, BK=32`, 128 threads = 4 Wave32).
/// Designed for speculative-decode / small-batch verification (`N = 2..16`): all 4 subgroups share one 16x32 X tile
/// (`lds_X[640]` loaded solely by Wave32 #0 with zero warp divergence) and split 64 output rows (`16` rows/wave,
/// 1 accumulator/wave -> 4x lower VGPR pressure and zero wasted N-columns vs `BN=64`).
pub fn emitWmmaGemmN16(allocator: std.mem.Allocator, kind: WeightKind) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int8});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer8BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.caps, Op.Capability, &.{Cap.CooperativeMatrixKHR});

    try b.emitStr(&b.exts, Op.Extension, &.{}, "SPV_KHR_cooperative_matrix", &.{});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u16 = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_v2f16 = b.id();
    const t_fn = b.id();

    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u16, 16, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v2f16, t_f16, 2 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_6 = b.id();
    const c_7 = b.id();
    const c_8 = b.id();
    const c_15 = b.id();
    const c_16 = b.id();
    const c_24 = b.id();
    const c_31 = b.id();
    const c_32 = b.id();
    const c_40 = b.id();
    const c_255 = b.id();
    const c_640 = b.id();
    const c_1024 = b.id();
    const c_2560 = b.id();
    const c_barrier_sem = b.id();
    const c_f32_mid = b.id();
    const c_f16_zero = b.id();

    const const_pairs = [_][2]u32{
        .{ c_0, 0 },       .{ c_1, 1 },       .{ c_2, 2 },       .{ c_3, 3 },
        .{ c_4, 4 },       .{ c_5, 5 },       .{ c_6, 6 },       .{ c_7, 7 },
        .{ c_8, 8 },       .{ c_15, 15 },     .{ c_16, 16 },     .{ c_24, 24 },
        .{ c_31, 31 },     .{ c_32, 32 },     .{ c_40, 40 },     .{ c_255, 255 },
        .{ c_640, 640 },   .{ c_1024, 1024 }, .{ c_2560, 2560 }, .{ c_barrier_sem, 0x108 },
    };
    for (const_pairs) |cp| try b.emit(&b.types, Op.Constant, &.{ t_u32, cp[0], cp[1] });
    const mid_f32: f32 = if (kind == .q8_planar) 128.0 else 8.0;
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_mid, @bitCast(mid_f32) });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_f16, c_f16_zero });

    const t_matA = b.id();
    const t_matB = b.id();
    const t_matC = b.id();
    const c_matC_zero = b.id();
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matA, t_f16, c_3, c_16, c_16, c_0 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matB, t_f16, c_3, c_16, c_16, c_1 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matC, t_f32, c_3, c_16, c_16, c_2 });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_matC, c_matC_zero });

    const t_r_u32 = b.id();
    const t_s_u32 = b.id();
    const t_p_s_u32 = b.id();
    const t_p_u32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u32, t_r_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u32, SC.PhysicalStorageBuffer, t_s_u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u32, SC.PhysicalStorageBuffer, t_u32 });

    const t_r_u16 = b.id();
    const t_s_u16 = b.id();
    const t_p_s_u16 = b.id();
    const t_p_u16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u16, t_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u16, t_r_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u16, SC.PhysicalStorageBuffer, t_s_u16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u16, SC.PhysicalStorageBuffer, t_u16 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    const pc_offs = [_]u32{ 0, 8, 16, 24, 28, 32, 36, 40, 44 };
    for (pc_offs, 0..) |off, mi| try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, @intCast(mi), Dec.Offset, off });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const t_p_in_u32 = b.id();
    const v_wgid = b.id();
    const v_tid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_u32, SC.Input, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_wgid, SC.Input });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_u32, v_tid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_wgid, Dec.BuiltIn, BI.WorkgroupId });
    try b.emit(&b.decor, Op.Decorate, &.{ v_tid, Dec.BuiltIn, BI.LocalInvocationIndex });

    // lds_W[2560]f16 (64 x 40 = 5 KB), lds_X[640]f16 (16 x 40 = 1.25 KB), lds_C[1024]f32 (4 KB) -> 10.25 KB total!
    const t_arr_2560_f16 = b.id();
    const t_arr_640_f16 = b.id();
    const t_p_wg_arr_w = b.id();
    const t_p_wg_arr_x = b.id();
    const t_p_wg_f16 = b.id();
    const v_lds_w = b.id();
    const v_lds_x = b.id();
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_2560_f16, t_f16, c_2560 });
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_640_f16, t_f16, c_640 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_w, SC.Workgroup, t_arr_2560_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_x, SC.Workgroup, t_arr_640_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f16, SC.Workgroup, t_f16 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_w, v_lds_w, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_x, v_lds_x, SC.Workgroup });

    const t_arr_1024_f32 = b.id();
    const t_p_wg_arr_f32 = b.id();
    const t_p_wg_f32 = b.id();
    const v_lds_c = b.id();
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_1024_f32, t_f32, c_1024 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_f32, SC.Workgroup, t_arr_1024_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f32, SC.Workgroup, t_f32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_f32, v_lds_c, SC.Workgroup });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_wgid, v_tid, v_pc, v_lds_w, v_lds_x, v_lds_c });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 128, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    const lbl_entry = b.id();
    try b.emit(&b.body, Op.Label, &.{lbl_entry});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, idx_c: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, idx_c });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const w_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const x_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const y_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const M_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const N_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_4);
    const K_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_5);
    const param_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_6);
    const y_stride = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_7);
    const m_off = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_8);

    const p_w_u32_buf = b.id();
    const p_w_u16_buf = b.id();
    const p_x_u32_buf = b.id();
    const p_y_f32_buf = b.id();
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_w_u32_buf, w_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u16, p_w_u16_buf, w_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_x_u32_buf, x_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_y_f32_buf, y_addr });

    const wgid = b.id();
    const tid = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, wgid, v_wgid });
    try b.emit(&b.body, Op.Load, &.{ t_u32, tid, v_tid });
    const wgx = b.id();
    const wgy = b.id();
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgx, wgid, 0 });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgy, wgid, 1 });

    const m0 = try b.shl(t_u32, wgx, c_6); // wgx * 64
    const n0 = try b.shl(t_u32, wgy, c_4); // wgy * 16

    const row64 = try b.shr(t_u32, tid, c_1); // 0..63
    const half2 = try b.band(t_u32, tid, c_1); // 0..1
    const col16 = try b.shl(t_u32, half2, c_4); // 0 or 16
    const lds_row_base = try b.iadd(t_u32, try b.imul(t_u32, row64, c_40), col16);

    const gm_load = try b.iadd(t_u32, m0, row64);
    const gm_abs = try b.iadd(t_u32, m_off, gm_load);
    const gm_ok = try b.ult(t_bool, gm_load, M_val);

    const in_x_tile = try b.ult(t_bool, row64, c_16); // Wave32 #0 (tid 0..31) loads all 16x32 X!
    const gn_load = try b.iadd(t_u32, n0, row64);
    const gn_ok = try b.ult(t_bool, gn_load, N_val);

    const k_div2 = try b.shr(t_u32, K_val, c_1);
    const k_div32 = try b.shr(t_u32, K_val, c_5);
    const k_div16 = try b.shr(t_u32, K_val, c_4);
    const x_row_u32_base = try b.iadd(t_u32, try b.imul(t_u32, gn_load, k_div2), try b.shl(t_u32, half2, c_3));

    var w_nib_u32_base: u32 = 0;
    var w_sc_u16_base: u32 = 0;
    if (kind == .iron_int4) {
        const ti = try b.udiv(t_u32, gm_abs, param_val);
        const lr = try b.umod(t_u32, gm_abs, param_val);
        const tb = try b.imul(t_u32, param_val, try b.iadd(t_u32, k_div2, k_div16));
        const t_base_b = try b.imul(t_u32, ti, tb);
        const nib_b = try b.iadd(t_u32, t_base_b, try b.iadd(t_u32, try b.imul(t_u32, lr, k_div2), try b.shl(t_u32, half2, c_3)));
        w_nib_u32_base = try b.shr(t_u32, nib_b, c_2);
        const sc_b = try b.iadd(t_u32, t_base_b, try b.imul(t_u32, param_val, k_div2));
        w_sc_u16_base = try b.iadd(t_u32, try b.shr(t_u32, sc_b, c_1), try b.imul(t_u32, lr, k_div32));
    } else if (kind == .q4_planar) {
        const w_b = try b.iadd(t_u32, try b.imul(t_u32, gm_abs, k_div2), col16);
        w_nib_u32_base = try b.shr(t_u32, w_b, c_2);
        const k_div4 = try b.shr(t_u32, K_val, c_2);
        const sc_off_u16 = try b.imul(t_u32, param_val, k_div4);
        w_sc_u16_base = try b.iadd(t_u32, sc_off_u16, try b.imul(t_u32, gm_abs, k_div32));
    } else {
        const w_b = try b.iadd(t_u32, try b.imul(t_u32, gm_abs, K_val), col16);
        w_nib_u32_base = try b.shr(t_u32, w_b, c_2);
        const sc_off_u16 = try b.imul(t_u32, param_val, k_div2);
        w_sc_u16_base = try b.iadd(t_u32, sc_off_u16, try b.imul(t_u32, gm_abs, k_div32));
    }

    // 4 Wave32 subgroups split M = 4 x 16 = 64 rows, all sharing N = 16 columns
    const sg = try b.shr(t_u32, tid, c_5);
    const lane = try b.band(t_u32, tid, c_31);
    const wm_row0 = try b.shl(t_u32, sg, c_4); // 0, 16, 32, 48
    const sg_lds_c_base = try b.shl(t_u32, sg, c_8); // sg * 256

    const lds_b0_k0 = try b.imul(t_u32, wm_row0, c_40);
    const lds_b0_k1 = try b.iadd(t_u32, lds_b0_k0, c_16);

    const lbl_loop_hdr = b.id();
    const lbl_loop_body = b.id();
    const lbl_loop_cont = b.id();
    const lbl_loop_exit = b.id();

    const phi_k = b.id();
    const phi_c00 = b.id();
    const next_k = b.id();
    const next_c00 = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_loop_hdr});

    try b.emit(&b.body, Op.Label, &.{lbl_loop_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_k, c_0, lbl_entry, next_k, lbl_loop_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_matC, phi_c00, c_matC_zero, lbl_entry, next_c00, lbl_loop_cont });

    const k_cond = try b.ult(t_bool, phi_k, K_val);
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_loop_exit, lbl_loop_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ k_cond, lbl_loop_body, lbl_loop_exit });

    try b.emit(&b.body, Op.Label, &.{lbl_loop_body});

    // --- 1. Load & dequantize W tile [64 x 32] into lds_W ---
    const lbl_w_then = b.id();
    const lbl_w_else = b.id();
    const lbl_w_merge = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_w_merge, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ gm_ok, lbl_w_then, lbl_w_else });

    try b.emit(&b.body, Op.Label, &.{lbl_w_then});
    {
        const k_blk = try b.shr(t_u32, phi_k, c_5);
        const sc_idx = try b.iadd(t_u32, w_sc_u16_base, k_blk);
        const p_sc = b.id();
        const sc_u16 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_u16, p_sc, p_w_u16_buf, c_0, sc_idx });
        try b.emit(&b.body, Op.Load, &.{ t_u16, sc_u16, p_sc, 2, 2 });
        const sc_u32 = try b.uconv(t_u32, sc_u16);
        const sc_bits = try b.shl(t_u32, sc_u32, c_16);
        const sc_f32 = try b.bitcast(t_f32, sc_bits);

        if (kind == .iron_int4) {
            const w_idx0 = try b.iadd(t_u32, w_nib_u32_base, try b.shr(t_u32, phi_k, c_3));
            const w_idx1 = try b.iadd(t_u32, w_idx0, c_1);
            const p_w0 = b.id();
            const p_w1 = b.id();
            const w0 = b.id();
            const w1 = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w0, p_w_u32_buf, c_0, w_idx0 });
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w1, p_w_u32_buf, c_0, w_idx1 });
            try b.emit(&b.body, Op.Load, &.{ t_u32, w0, p_w0, 2, 4 });
            try b.emit(&b.body, Op.Load, &.{ t_u32, w1, p_w1, 2, 4 });

            const shifts = [_]u32{ c_0, c_4, c_8, b.id(), c_16, b.id(), c_24, b.id() };
            try b.emit(&b.types, Op.Constant, &.{ t_u32, shifts[3], 12 });
            try b.emit(&b.types, Op.Constant, &.{ t_u32, shifts[5], 20 });
            try b.emit(&b.types, Op.Constant, &.{ t_u32, shifts[7], 28 });

            const words2 = [2]u32{ w0, w1 };
            for (0..2) |wi| {
                for (0..8) |ni| {
                    const elem_j: u32 = @intCast(wi * 8 + ni);
                    const shifted = if (ni == 0) words2[wi] else try b.shr(t_u32, words2[wi], shifts[ni]);
                    const nib = try b.band(t_u32, shifted, c_15);
                    const nf = try b.u2f(t_f32, nib);
                    const centered = try b.fsub(t_f32, nf, c_f32_mid);
                    const scaled = try b.fmul(t_f32, centered, sc_f32);
                    const vf16 = try b.fconv(t_f16, scaled);

                    const j_c = b.id();
                    try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, elem_j });
                    const dst_idx = if (elem_j == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
                    const p_dst = b.id();
                    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
                    try b.emit(&b.body, Op.Store, &.{ p_dst, vf16 });
                }
            }
        } else if (kind == .q4_planar) {
            const pair_idx = try b.shr(t_u32, k_blk, c_1);
            const is_hi = try b.band(t_u32, k_blk, c_1);
            const nib_shift = try b.shl(t_u32, is_hi, c_2);
            const w_idx0 = try b.iadd(t_u32, w_nib_u32_base, try b.shl(t_u32, pair_idx, c_3));
            const byte_shifts = [4]u32{ c_0, c_8, c_16, c_24 };
            for (0..4) |wi| {
                const wi_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, wi_c, @intCast(wi) });
                const idx_w = if (wi == 0) w_idx0 else try b.iadd(t_u32, w_idx0, wi_c);
                const p_w = b.id();
                const w_val = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w, p_w_u32_buf, c_0, idx_w });
                try b.emit(&b.body, Op.Load, &.{ t_u32, w_val, p_w, 2, 4 });
                for (0..4) |bi| {
                    const elem_j: u32 = @intCast(wi * 4 + bi);
                    const bsh = if (bi == 0) w_val else try b.shr(t_u32, w_val, byte_shifts[bi]);
                    const sh = try b.shr(t_u32, bsh, nib_shift);
                    const nib = try b.band(t_u32, sh, c_15);
                    const nf = try b.u2f(t_f32, nib);
                    const centered = try b.fsub(t_f32, nf, c_f32_mid);
                    const scaled = try b.fmul(t_f32, centered, sc_f32);
                    const vf16 = try b.fconv(t_f16, scaled);

                    const j_c = b.id();
                    try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, elem_j });
                    const dst_idx = if (elem_j == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
                    const p_dst = b.id();
                    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
                    try b.emit(&b.body, Op.Store, &.{ p_dst, vf16 });
                }
            }
        } else {
            const w_idx0 = try b.iadd(t_u32, w_nib_u32_base, try b.shr(t_u32, phi_k, c_2));
            const byte_shifts = [4]u32{ c_0, c_8, c_16, c_24 };
            for (0..4) |wi| {
                const wi_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, wi_c, @intCast(wi) });
                const idx_w = if (wi == 0) w_idx0 else try b.iadd(t_u32, w_idx0, wi_c);
                const p_w = b.id();
                const w_val = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w, p_w_u32_buf, c_0, idx_w });
                try b.emit(&b.body, Op.Load, &.{ t_u32, w_val, p_w, 2, 4 });
                for (0..4) |bi| {
                    const elem_j: u32 = @intCast(wi * 4 + bi);
                    const sh = if (bi == 0) w_val else try b.shr(t_u32, w_val, byte_shifts[bi]);
                    const u8v = try b.band(t_u32, sh, c_255);
                    const uf = try b.u2f(t_f32, u8v);
                    const centered = try b.fsub(t_f32, uf, c_f32_mid);
                    const scaled = try b.fmul(t_f32, centered, sc_f32);
                    const vf16 = try b.fconv(t_f16, scaled);

                    const j_c = b.id();
                    try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, elem_j });
                    const dst_idx = if (elem_j == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
                    const p_dst = b.id();
                    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
                    try b.emit(&b.body, Op.Store, &.{ p_dst, vf16 });
                }
            }
        }
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_w_merge});

    try b.emit(&b.body, Op.Label, &.{lbl_w_else});
    for (0..16) |ej| {
        const j_c = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, @intCast(ej) });
        const dst_idx = if (ej == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
        const p_dst = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_w, dst_idx });
        try b.emit(&b.body, Op.Store, &.{ p_dst, c_f16_zero });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_w_merge});
    try b.emit(&b.body, Op.Label, &.{lbl_w_merge});

    // --- 2. Load X tile [16 x 32] f16 into lds_X using Wave32 #0 only (zero warp divergence!) ---
    const lbl_x_outer_then = b.id();
    const lbl_x_outer_merge = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_x_outer_merge, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ in_x_tile, lbl_x_outer_then, lbl_x_outer_merge });

    try b.emit(&b.body, Op.Label, &.{lbl_x_outer_then});
    {
        const lbl_x_then = b.id();
        const lbl_x_else = b.id();
        const lbl_x_merge = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_x_merge, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ gn_ok, lbl_x_then, lbl_x_else });

        try b.emit(&b.body, Op.Label, &.{lbl_x_then});
        {
            const x_idx0 = try b.iadd(t_u32, x_row_u32_base, try b.shr(t_u32, phi_k, c_1));
            for (0..8) |xi| {
                const xi_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, xi_c, @intCast(xi) });
                const idx_x = if (xi == 0) x_idx0 else try b.iadd(t_u32, x_idx0, xi_c);
                const p_x = b.id();
                const x_u32 = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_x, p_x_u32_buf, c_0, idx_x });
                try b.emit(&b.body, Op.Load, &.{ t_u32, x_u32, p_x, 2, 4 });
                const x_v2 = try b.bitcast(t_v2f16, x_u32);
                const xf0 = b.id();
                const xf1 = b.id();
                try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, xf0, x_v2, 0 });
                try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, xf1, x_v2, 1 });

                const j0_c = b.id();
                const j1_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, j0_c, @intCast(xi * 2) });
                try b.emit(&b.types, Op.Constant, &.{ t_u32, j1_c, @intCast(xi * 2 + 1) });
                const d0 = if (xi == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j0_c);
                const d1 = try b.iadd(t_u32, lds_row_base, j1_c);
                const pd0 = b.id();
                const pd1 = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd0, v_lds_x, d0 });
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd1, v_lds_x, d1 });
                try b.emit(&b.body, Op.Store, &.{ pd0, xf0 });
                try b.emit(&b.body, Op.Store, &.{ pd1, xf1 });
            }
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_x_merge});

        try b.emit(&b.body, Op.Label, &.{lbl_x_else});
        for (0..16) |ej| {
            const j_c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, j_c, @intCast(ej) });
            const dst_idx = if (ej == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j_c);
            const p_dst = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, p_dst, v_lds_x, dst_idx });
            try b.emit(&b.body, Op.Store, &.{ p_dst, c_f16_zero });
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_x_merge});
        try b.emit(&b.body, Op.Label, &.{lbl_x_merge});
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_x_outer_merge});
    try b.emit(&b.body, Op.Label, &.{lbl_x_outer_merge});

    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // --- 3. Hardware 16x16x16 WMMA (2 K-substeps x 1x1 tile = 2 WMMAs / subgroup!) ---
    const loadMat = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_m: u32, lds_v: u32, idx_v: u32, row_maj: u32, stride: u32) !u32 {
            const p = bb.id();
            const m = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, lds_v, idx_v });
            try bb.emit(&bb.body, Op.CooperativeMatrixLoadKHR, &.{ t_m, m, p, row_maj, stride });
            return m;
        }
    }.go;

    const a0_0 = try loadMat(&b, t_p_wg_f16, t_matA, v_lds_x, c_0, c_0, c_40);
    const b0_0 = try loadMat(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b0_k0, c_1, c_40);
    const m00 = b.id();
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, m00, a0_0, b0_0, phi_c00 });

    const a0_1 = try loadMat(&b, t_p_wg_f16, t_matA, v_lds_x, c_16, c_0, c_40);
    const b0_1 = try loadMat(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b0_k1, c_1, c_40);
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, next_c00, a0_1, b0_1, m00 });

    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    try b.emit(&b.body, Op.Branch, &.{lbl_loop_cont});

    try b.emit(&b.body, Op.Label, &.{lbl_loop_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_k, phi_k, c_32 });
    try b.emit(&b.body, Op.Branch, &.{lbl_loop_hdr});

    // --- Epilogue: 1 single 16x16 store per subgroup ---
    try b.emit(&b.body, Op.Label, &.{lbl_loop_exit});
    const p_sg_c = b.id();
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_sg_c, v_lds_c, sg_lds_c_base });
    try b.emit(&b.body, Op.CooperativeMatrixStoreKHR, &.{ p_sg_c, phi_c00, c_0, c_16 });
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    const lane_c = try b.band(t_u32, lane, c_15);
    const lane_r0 = try b.shr(t_u32, lane, c_4);
    const base_m = try b.iadd(t_u32, m0, wm_row0);
    const out_m = try b.iadd(t_u32, base_m, lane_c);
    const m_ok = try b.ult(t_bool, out_m, M_val);

    for (0..8) |st| {
        const st_c = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, st_c, @intCast(st * 2) });
        const lr_q = if (st == 0) lane_r0 else try b.iadd(t_u32, lane_r0, st_c);
        const out_n = try b.iadd(t_u32, n0, lr_q);
        const n_ok = try b.ult(t_bool, out_n, N_val);
        const both_ok = try b.land(t_bool, n_ok, m_ok);

        const lbl_st_t = b.id();
        const lbl_st_m = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_st_m, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ both_ok, lbl_st_t, lbl_st_m });
        try b.emit(&b.body, Op.Label, &.{lbl_st_t});
        {
            const c_idx = try b.iadd(t_u32, sg_lds_c_base, try b.iadd(t_u32, try b.shl(t_u32, lr_q, c_4), lane_c));
            const p_lc = b.id();
            const val = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_lc, v_lds_c, c_idx });
            try b.emit(&b.body, Op.Load, &.{ t_f32, val, p_lc });

            const y_idx = try b.iadd(t_u32, try b.imul(t_u32, out_n, y_stride), out_m);
            const p_y = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, p_y, p_y_f32_buf, c_0, y_idx });
            try b.emit(&b.body, Op.Store, &.{ p_y, val, 2, 4 });
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_st_m});
        try b.emit(&b.body, Op.Label, &.{lbl_st_m});
    }

    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit a Wave32 `N = 1` GEMV for planar weights (`.q4_planar`, `.q8_planar`): `y[row] = dot(W[row], x)`.
/// `LocalSize(128,1,1)`: one Wave32 subgroup per output row (4 rows per workgroup). Each lane walks the
/// 32-element groups `g = lane, lane+32, ...` (up to 4 per lane, so `K <= 4096`), decodes its 32 weights,
/// multiplies by the f16 activations and the BF16 group scale, then the row is reduced through LDS.
/// Push constants are the same as the WMMA kernel (`N` and `y_stride` are ignored).
pub fn emitGemvPlanar(allocator: std.mem.Allocator, kind: WeightKind) ![]u32 {
    if (kind == .iron_int4) return error.UnsupportedWeightKind;
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int8});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer8BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u16 = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_v2f16 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u16, 16, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v2f16, t_f16, 2 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_8 = b.id();
    const c_15 = b.id();
    const c_16 = b.id();
    const c_24 = b.id();
    const c_31 = b.id();
    const c_32 = b.id();
    const c_64 = b.id();
    const c_96 = b.id();
    const c_128 = b.id();
    const c_255 = b.id();
    const c_barrier_sem = b.id();
    const c_f32_mid = b.id();
    const c_f32_zero = b.id();
    const cps = [_][2]u32{
        .{ c_0, 0 },     .{ c_1, 1 },     .{ c_2, 2 },    .{ c_3, 3 },
        .{ c_4, 4 },     .{ c_5, 5 },     .{ c_8, 8 },    .{ c_15, 15 },
        .{ c_16, 16 },   .{ c_24, 24 },   .{ c_31, 31 },  .{ c_32, 32 },
        .{ c_64, 64 },   .{ c_96, 96 },   .{ c_128, 128 }, .{ c_255, 255 },
        .{ c_barrier_sem, 0x108 },
    };
    for (cps) |cp| try b.emit(&b.types, Op.Constant, &.{ t_u32, cp[0], cp[1] });
    const mid_f32: f32 = if (kind == .q8_planar) 128.0 else 8.0;
    const zero_f32: f32 = 0.0;
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_mid, @bitCast(mid_f32) });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_zero, @bitCast(zero_f32) });

    // PhysicalStorageBuffer views: u32, u16, f32
    const t_r_u32 = b.id();
    const t_s_u32 = b.id();
    const t_p_s_u32 = b.id();
    const t_p_u32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u32, t_r_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u32, SC.PhysicalStorageBuffer, t_s_u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u32, SC.PhysicalStorageBuffer, t_u32 });

    const t_r_u16 = b.id();
    const t_s_u16 = b.id();
    const t_p_s_u16 = b.id();
    const t_p_u16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u16, t_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u16, t_r_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u16, SC.PhysicalStorageBuffer, t_s_u16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u16, SC.PhysicalStorageBuffer, t_u16 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    // Push constants (same block as the WMMA kernel)
    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    const pc_offs = [_]u32{ 0, 8, 16, 24, 28, 32, 36, 40, 44 };
    for (pc_offs, 0..) |off, mi| try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, @intCast(mi), Dec.Offset, off });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    // Built-ins
    const t_p_in_v3u32 = b.id();
    const t_p_in_u32 = b.id();
    const v_wgid = b.id();
    const v_tid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_u32, SC.Input, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_wgid, SC.Input });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_u32, v_tid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_wgid, Dec.BuiltIn, BI.WorkgroupId });
    try b.emit(&b.decor, Op.Decorate, &.{ v_tid, Dec.BuiltIn, BI.LocalInvocationIndex });

    // LDS reduction scratch: 128 f32
    const t_arr_128_f32 = b.id();
    const t_p_wg_arr_f32 = b.id();
    const t_p_wg_f32 = b.id();
    const v_lds = b.id();
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_128_f32, t_f32, c_128 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_f32, SC.Workgroup, t_arr_128_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f32, SC.Workgroup, t_f32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_f32, v_lds, SC.Workgroup });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_wgid, v_tid, v_pc, v_lds });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 128, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    const lbl_entry = b.id();
    try b.emit(&b.body, Op.Label, &.{lbl_entry});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, idx_c: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, idx_c });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;
    // push-constant member indices: w=0 x=1 y=2 M=3 N=4 K=5 param=6 y_stride=7 m_off=8
    const c_idx_m = c_3;
    const c_idx_k = c_5;
    const c_idx_param = b.id();
    const c_idx_moff = c_8;
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_idx_param, 6 });
    const w_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const x_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const y_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const M_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_idx_m);
    const K_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_idx_k);
    const param_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_idx_param);
    const m_off = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_idx_moff);

    const p_w_u32_buf = b.id();
    const p_w_u16_buf = b.id();
    const p_x_u32_buf = b.id();
    const p_y_f32_buf = b.id();
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_w_u32_buf, w_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u16, p_w_u16_buf, w_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_x_u32_buf, x_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_y_f32_buf, y_addr });

    const wgid = b.id();
    const tid = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, wgid, v_wgid });
    try b.emit(&b.body, Op.Load, &.{ t_u32, tid, v_tid });
    const wgx = b.id();
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgx, wgid, 0 });

    const sg = try b.shr(t_u32, tid, c_5);
    const lane = try b.band(t_u32, tid, c_31);
    const out_m = try b.iadd(t_u32, try b.shl(t_u32, wgx, c_2), sg);
    const row_ok = try b.ult(t_bool, out_m, M_val);
    const out_m_eff = try b.select(t_u32, row_ok, out_m, c_0);
    const gm_abs = try b.iadd(t_u32, m_off, out_m_eff);

    const k_div32 = try b.shr(t_u32, K_val, c_5);
    var w_row_u32: u32 = 0; // u32 index of the first weight word of this row
    var sc_row_u16: u32 = 0; // u16 index of this row's first scale
    if (kind == .q4_planar) {
        // nibbles: row * (K/2) bytes = row * (K/8) u32s; scales at param * (K/4) u16s
        w_row_u32 = try b.imul(t_u32, gm_abs, try b.shr(t_u32, K_val, c_3));
        sc_row_u16 = try b.iadd(t_u32, try b.imul(t_u32, param_val, try b.shr(t_u32, K_val, c_2)), try b.imul(t_u32, gm_abs, k_div32));
    } else {
        // bytes: row * K = row * (K/4) u32s; scales at param * (K/2) u16s
        w_row_u32 = try b.imul(t_u32, gm_abs, try b.shr(t_u32, K_val, c_2));
        sc_row_u16 = try b.iadd(t_u32, try b.imul(t_u32, param_val, try b.shr(t_u32, K_val, c_1)), try b.imul(t_u32, gm_abs, k_div32));
    }

    const byte_shifts = [4]u32{ c_0, c_8, c_16, c_24 };
    const it_off = [4]u32{ c_0, c_32, c_64, c_96 };
    var acc_lane: u32 = c_f32_zero;
    for (0..4) |it| {
        const g = if (it == 0) lane else try b.iadd(t_u32, lane, it_off[it]);
        const valid = try b.ult(t_bool, g, k_div32);
        const g_eff = try b.select(t_u32, valid, g, c_0);

        // BF16 group scale
        const sc_idx = try b.iadd(t_u32, sc_row_u16, g_eff);
        const p_sc = b.id();
        const sc_u16 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_u16, p_sc, p_w_u16_buf, c_0, sc_idx });
        try b.emit(&b.body, Op.Load, &.{ t_u16, sc_u16, p_sc, 2, 2 });
        const sc_f32 = try b.bitcast(t_f32, try b.shl(t_u32, try b.uconv(t_u32, sc_u16), c_16));

        var w_idx0: u32 = 0;
        var nib_shift: u32 = c_0;
        if (kind == .q4_planar) {
            w_idx0 = try b.iadd(t_u32, w_row_u32, try b.shl(t_u32, try b.shr(t_u32, g_eff, c_1), c_3)); // pair * 8 u32s
            nib_shift = try b.shl(t_u32, try b.band(t_u32, g_eff, c_1), c_2); // 0 or 4
        } else {
            w_idx0 = try b.iadd(t_u32, w_row_u32, try b.shl(t_u32, g_eff, c_3)); // group * 8 u32s
        }
        const x_idx0 = try b.shl(t_u32, g_eff, c_4); // group * 16 u32s (32 f16)

        var sum: u32 = c_f32_zero;
        for (0..8) |wi| {
            const wi_c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, wi_c, @intCast(wi) });
            const idx_w = if (wi == 0) w_idx0 else try b.iadd(t_u32, w_idx0, wi_c);
            const p_w = b.id();
            const w_val = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_w, p_w_u32_buf, c_0, idx_w });
            try b.emit(&b.body, Op.Load, &.{ t_u32, w_val, p_w, 2, 4 });

            var xf: [4]u32 = undefined;
            for (0..2) |xw| {
                const xo_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, xo_c, @intCast(wi * 2 + xw) });
                const idx_x = if (wi * 2 + xw == 0) x_idx0 else try b.iadd(t_u32, x_idx0, xo_c);
                const p_x = b.id();
                const x_u32 = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_u32, p_x, p_x_u32_buf, c_0, idx_x });
                try b.emit(&b.body, Op.Load, &.{ t_u32, x_u32, p_x, 2, 4 });
                const x_v2 = try b.bitcast(t_v2f16, x_u32);
                const h0 = b.id();
                const h1 = b.id();
                try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, h0, x_v2, 0 });
                try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, h1, x_v2, 1 });
                xf[xw * 2 + 0] = try b.fconv(t_f32, h0);
                xf[xw * 2 + 1] = try b.fconv(t_f32, h1);
            }
            for (0..4) |bi| {
                var wv = if (bi == 0) w_val else try b.shr(t_u32, w_val, byte_shifts[bi]);
                if (kind == .q4_planar) {
                    wv = try b.band(t_u32, try b.shr(t_u32, wv, nib_shift), c_15);
                } else {
                    wv = try b.band(t_u32, wv, c_255);
                }
                const centered = try b.fsub(t_f32, try b.u2f(t_f32, wv), c_f32_mid);
                sum = try b.fadd(t_f32, sum, try b.fmul(t_f32, centered, xf[bi]));
            }
        }
        const contrib = try b.fmul(t_f32, sum, sc_f32);
        acc_lane = try b.fadd(t_f32, acc_lane, try b.select(t_f32, valid, contrib, c_f32_zero));
    }

    // Row reduction across the 32 lanes through LDS (all 128 threads reach every barrier)
    const p_self = b.id();
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_self, v_lds, tid });
    try b.emit(&b.body, Op.Store, &.{ p_self, acc_lane });
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    const strides = [5]u32{ c_16, c_8, c_4, c_2, c_1 };
    for (strides) |st_c| {
        const in_range = try b.ult(t_bool, lane, st_c);
        const other_idx = try b.select(t_u32, in_range, try b.iadd(t_u32, tid, st_c), tid);
        const p_o = b.id();
        const v_other = b.id();
        const v_self = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_o, v_lds, other_idx });
        try b.emit(&b.body, Op.Load, &.{ t_f32, v_other, p_o });
        try b.emit(&b.body, Op.Load, &.{ t_f32, v_self, p_self });
        const added = try b.fadd(t_f32, v_self, try b.select(t_f32, in_range, v_other, c_f32_zero));
        try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
        try b.emit(&b.body, Op.Store, &.{ p_self, added });
        try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    }

    const lane0 = try b.ult(t_bool, lane, c_1);
    const do_store = try b.land(t_bool, lane0, row_ok);
    const lbl_st_t = b.id();
    const lbl_st_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_st_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ do_store, lbl_st_t, lbl_st_m });
    try b.emit(&b.body, Op.Label, &.{lbl_st_t});
    {
        const val = b.id();
        try b.emit(&b.body, Op.Load, &.{ t_f32, val, p_self });
        const p_y = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, p_y, p_y_f32_buf, c_0, out_m });
        try b.emit(&b.body, Op.Store, &.{ p_y, val, 2, 4 });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_st_m});
    try b.emit(&b.body, Op.Label, &.{lbl_st_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

test "vk_spv emitGemvPlanar produces valid SPIR-V headers for Q4 and Q8 planar" {
    const a = std.testing.allocator;
    inline for (.{ WeightKind.q4_planar, WeightKind.q8_planar }) |k| {
        const spv = try emitGemvPlanar(a, k);
        defer a.free(spv);
        try std.testing.expectEqual(@as(u32, SPV_MAGIC), spv[0]);
        try std.testing.expectEqual(@as(u32, SPV_VERSION_1_6), spv[1]);
        try std.testing.expect(spv.len > 200);
    }
    try std.testing.expectError(error.UnsupportedWeightKind, emitGemvPlanar(a, .iron_int4));
}

/// Push constants for Batched Multi-Expert MoE IRON INT4 WMMA (`BM=64, BN=32, BK=32`, 128 threads, 3D grid):
///   `jobs` array: `[n_jobs][4]u32` where `[0]=eid, [1]=tok_off, [2]=cnt, [3]=0`.
///   `pairs` array: `[N * 8]u32` where `pair_idx = tok * 8 + slot` (`tok = pair_idx >> 3`).
pub const MoePushConstants = extern struct {
    w_base_addr: u64,
    x_addr: u64,
    y_addr: u64,
    jobs_addr: u64,
    pairs_addr: u64,
    M: u32,
    K: u32,
    mi: u32,
    exp_stride_bytes: u32,
};

pub const SwigluPushConstants = extern struct {
    gu_addr: u64,
    mid_addr: u64,
    total_pairs: u32,
    exp_ff: u32,
};

pub const ReducePushConstants = extern struct {
    dn_addr: u64,
    slot_w_addr: u64,
    bout_addr: u64,
    N: u32,
    hidden: u32,
};

pub const SnakePushConstants = extern struct {
    x_addr: u64,
    alpha_addr: u64,
    inv_beta_addr: u64,
    total_elems: u32,
    W: u32,
    C: u32,
    _pad: u32 = 0,
};

pub const Im2Col3x3PushConstants = extern struct {
    x_addr: u64,
    col_addr: u64,
    H: u32,
    W: u32,
    C: u32,
    h_start: u32,
    cur_h: u32,
    _pad: u32 = 0,
};

pub const TconvIm2ColPushConstants = extern struct {
    x_addr: u64,
    col_addr: u64,
    H: u32,
    W: u32,
    C: u32,
    h_start: u32,
    cur_h: u32,
    n_ky: u32,
    n_kx: u32,
    dy0_u: u32,
    dx0_u: u32,
    _pad: u32 = 0,
};

pub const HcSiluPushConstants = extern struct {
    lo_f32_addr: u64,
    lo_f16_addr: u64,
    inj_f32_addr: u64,
    N: u32,
    n_down: u32,
    extract_inj: u32,
    pad: u32 = 0,
};

pub const HcOutMixPushConstants = extern struct {
    xn_f16_addr: u64,
    gate_f32_addr: u64,
    cur_f32_addr: u64,
    N: u32,
    hidden: u32,
};

/// Emit Batched Multi-Expert IRON INT4 WMMA (`BM=64, BN=32, BK=32`, 4 Wave32 subgroups = 16_m x 32_n each!).
/// `is_down == false` (Gate+Up): reads `X_f16[pair >> 3, K]`, writes `Y_f32[pair, M]`.
/// `is_down == true`  (Down):    reads `mid_f16[pair, K]`,   writes `Y_f32[pair, M]`.
pub fn emitMoeWmma(allocator: std.mem.Allocator, is_down: bool) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int8});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer8BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.caps, Op.Capability, &.{Cap.CooperativeMatrixKHR});
    try b.emitStr(&b.exts, Op.Extension, &.{}, "SPV_KHR_cooperative_matrix", &.{});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u16 = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_v2f16 = b.id();
    const t_fn = b.id();

    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u16, 16, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v2f16, t_f16, 2 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_6 = b.id();
    const c_7 = b.id();
    const c_8 = b.id();
    const c_12 = b.id();
    const c_15 = b.id();
    const c_16 = b.id();
    const c_20 = b.id();
    const c_24 = b.id();
    const c_28 = b.id();
    const c_31 = b.id();
    const c_32 = b.id();
    const c_64 = b.id();
    const c_512 = b.id();
    const c_1024 = b.id();
    const c_2048 = b.id();
    const c_barrier_sem = b.id();
    const c_f32_8 = b.id();
    const c_f16_zero = b.id();

    const cps = [_][2]u32{
        .{ c_0, 0 },     .{ c_1, 1 },     .{ c_2, 2 },     .{ c_3, 3 },
        .{ c_4, 4 },     .{ c_5, 5 },     .{ c_6, 6 },     .{ c_7, 7 },
        .{ c_8, 8 },     .{ c_12, 12 },   .{ c_15, 15 },   .{ c_16, 16 },
        .{ c_20, 20 },   .{ c_24, 24 },   .{ c_28, 28 },   .{ c_31, 31 },
        .{ c_32, 32 },   .{ c_64, 64 },   .{ c_512, 512 }, .{ c_1024, 1024 },
        .{ c_2048, 2048 }, .{ c_barrier_sem, 0x108 },
    };
    for (cps) |cp| try b.emit(&b.types, Op.Constant, &.{ t_u32, cp[0], cp[1] });
    const f8: f32 = 8.0;
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_8, @bitCast(f8) });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_f16, c_f16_zero });

    // Cooperative Matrix types (Subgroup=3, 16x16)
    const t_matA = b.id();
    const t_matB = b.id();
    const t_matC = b.id();
    const c_matC_zero = b.id();
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matA, t_f16, c_3, c_16, c_16, c_0 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matB, t_f16, c_3, c_16, c_16, c_1 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matC, t_f32, c_3, c_16, c_16, c_2 });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_matC, c_matC_zero });

    // PhysicalStorageBuffer runtime-array blocks (u32, u16, f32)
    const t_r_u32 = b.id();
    const t_s_u32 = b.id();
    const t_p_s_u32 = b.id();
    const t_p_u32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u32, t_r_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u32, SC.PhysicalStorageBuffer, t_s_u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u32, SC.PhysicalStorageBuffer, t_u32 });

    const t_r_u16 = b.id();
    const t_s_u16 = b.id();
    const t_p_s_u16 = b.id();
    const t_p_u16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u16, t_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u16, t_r_u16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u16, SC.PhysicalStorageBuffer, t_s_u16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u16, SC.PhysicalStorageBuffer, t_u16 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    // PushConstant struct matching MoePushConstants
    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    const pc_offs = [_]u32{ 0, 8, 16, 24, 32, 40, 44, 48, 52 };
    for (pc_offs, 0..) |off, mi_i| try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, @intCast(mi_i), Dec.Offset, off });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    // BuiltIns
    const t_p_in_v3u32 = b.id();
    const t_p_in_u32 = b.id();
    const v_wgid = b.id();
    const v_tid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_u32, SC.Input, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_wgid, SC.Input });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_u32, v_tid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_wgid, Dec.BuiltIn, BI.WorkgroupId });
    try b.emit(&b.decor, Op.Decorate, &.{ v_tid, Dec.BuiltIn, BI.LocalInvocationIndex });

    // LDS: lds_W[2048]f16 (4 KB), lds_X[1024]f16 (2 KB), lds_C[1024]f32 (4 KB), lds_pairs[32]u32 (128 B) -> 10.1 KB!
    const t_arr_2048_f16 = b.id();
    const t_arr_1024_f16 = b.id();
    const t_arr_1024_f32 = b.id();
    const t_arr_32_u32 = b.id();
    const t_p_wg_arr_2k_f16 = b.id();
    const t_p_wg_arr_1k_f16 = b.id();
    const t_p_wg_arr_1k_f32 = b.id();
    const t_p_wg_arr_32_u32 = b.id();
    const t_p_wg_f16 = b.id();
    const t_p_wg_f32 = b.id();
    const t_p_wg_u32 = b.id();
    const v_lds_w = b.id();
    const v_lds_x = b.id();
    const v_lds_c = b.id();
    const v_lds_p = b.id();

    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_2048_f16, t_f16, c_2048 });
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_1024_f16, t_f16, c_1024 });
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_1024_f32, t_f32, c_1024 });
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_32_u32, t_u32, c_32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_2k_f16, SC.Workgroup, t_arr_2048_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_1k_f16, SC.Workgroup, t_arr_1024_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_1k_f32, SC.Workgroup, t_arr_1024_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_32_u32, SC.Workgroup, t_arr_32_u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f16, SC.Workgroup, t_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f32, SC.Workgroup, t_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_u32, SC.Workgroup, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_2k_f16, v_lds_w, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_1k_f16, v_lds_x, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_1k_f32, v_lds_c, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_32_u32, v_lds_p, SC.Workgroup });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_wgid, v_tid, v_pc, v_lds_w, v_lds_x, v_lds_c, v_lds_p });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 128, 1, 1 });

    // Body
    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    const lbl_entry = b.id();
    try b.emit(&b.body, Op.Label, &.{lbl_entry});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, idx_c: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, idx_c });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const w_base_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const x_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const y_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const jobs_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_3);
    const pairs_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_4);
    const M_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_5);
    const K_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_6);
    const mi_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_7);
    const exp_stride = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_8);

    const wgid = b.id();
    const tid = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, wgid, v_wgid });
    try b.emit(&b.body, Op.Load, &.{ t_u32, tid, v_tid });
    const wgx = b.id();
    const wgy = b.id();
    const wgz = b.id();
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgx, wgid, 0 });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgy, wgid, 1 });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, wgz, wgid, 2 });

    // Load job = jobs[wgz] -> { eid, tok_off, cnt }
    const p_jobs = b.id();
    const p_pairs = b.id();
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_jobs, jobs_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_pairs, pairs_addr });

    const job_base = try b.shl(t_u32, wgz, c_2); // wgz * 4
    const loadU32 = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, buf_p: u32, c0: u32, idx_v: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, buf_p, c0, idx_v });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p, 2, 4 });
            return v;
        }
    }.go;

    const job_eid = try loadU32(&b, t_p_u32, t_u32, p_jobs, c_0, job_base);
    const job_off = try loadU32(&b, t_p_u32, t_u32, p_jobs, c_0, try b.iadd(t_u32, job_base, c_1));
    const job_cnt = try loadU32(&b, t_p_u32, t_u32, p_jobs, c_0, try b.iadd(t_u32, job_base, c_2));

    const j0 = try b.shl(t_u32, wgy, c_5); // wgy * 32
    // Early return if j0 >= job_cnt (uniform across entire workgroup -> zero wasted waves!)
    const skip_wg = try b.uge(t_bool, j0, job_cnt);
    const lbl_ret = b.id();
    const lbl_work = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_work, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ skip_wg, lbl_ret, lbl_work });
    try b.emit(&b.body, Op.Label, &.{lbl_ret});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.Label, &.{lbl_work});

    // Load 32 pair indices into lds_pairs[0..31]
    const t_lt_32 = try b.ult(t_bool, tid, c_32);
    const lbl_p_t = b.id();
    const lbl_p_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_p_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ t_lt_32, lbl_p_t, lbl_p_m });
    try b.emit(&b.body, Op.Label, &.{lbl_p_t});
    {
        const j_idx = try b.iadd(t_u32, j0, tid);
        const j_ok = try b.ult(t_bool, j_idx, job_cnt);
        const lbl_pi_t = b.id();
        const lbl_pi_e = b.id();
        const lbl_pi_m = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_pi_m, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ j_ok, lbl_pi_t, lbl_pi_e });
        try b.emit(&b.body, Op.Label, &.{lbl_pi_t});
        const pv = try loadU32(&b, t_p_u32, t_u32, p_pairs, c_0, try b.iadd(t_u32, job_off, j_idx));
        const pp1 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_u32, pp1, v_lds_p, tid });
        try b.emit(&b.body, Op.Store, &.{ pp1, pv });
        try b.emit(&b.body, Op.Branch, &.{lbl_pi_m});
        try b.emit(&b.body, Op.Label, &.{lbl_pi_e});
        const pp0 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_u32, pp0, v_lds_p, tid });
        try b.emit(&b.body, Op.Store, &.{ pp0, c_0 });
        try b.emit(&b.body, Op.Branch, &.{lbl_pi_m});
        try b.emit(&b.body, Op.Label, &.{lbl_pi_m});
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_p_m});
    try b.emit(&b.body, Op.Label, &.{lbl_p_m});
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // Compute expert's 64-bit weight GPU address: w_exp_addr = w_base_addr + u64(eid) * u64(exp_stride)
    const eid_u64 = try b.uconv(t_u64, job_eid);
    const str_u64 = try b.uconv(t_u64, exp_stride);
    const w_exp_addr = try b.iadd(t_u64, w_base_addr, try b.imul(t_u64, eid_u64, str_u64));

    const p_w_u32_buf = b.id();
    const p_w_u16_buf = b.id();
    const p_x_u32_buf = b.id();
    const p_y_f32_buf = b.id();
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_w_u32_buf, w_exp_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u16, p_w_u16_buf, w_exp_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_x_u32_buf, x_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_y_f32_buf, y_addr });

    const m0 = try b.shl(t_u32, wgx, c_6); // wgx * 64
    const row64 = try b.shr(t_u32, tid, c_1); // 0..63
    const half2 = try b.band(t_u32, tid, c_1); // 0..1
    const col16 = try b.shl(t_u32, half2, c_4); // 0 or 16
    const lds_row_base = try b.iadd(t_u32, try b.shl(t_u32, row64, c_5), col16);

    const gm_load = try b.iadd(t_u32, m0, row64);
    const gm_ok = try b.ult(t_bool, gm_load, M_val);

    const k_div2 = try b.shr(t_u32, K_val, c_1);
    const k_div32 = try b.shr(t_u32, K_val, c_5);
    const k_div16 = try b.shr(t_u32, K_val, c_4);

    // IRON INT4 per-row addressing
    const ti = try b.udiv(t_u32, gm_load, mi_val);
    const lr = try b.umod(t_u32, gm_load, mi_val);
    const tb = try b.imul(t_u32, mi_val, try b.iadd(t_u32, k_div2, k_div16));
    const t_base_b = try b.imul(t_u32, ti, tb);
    const nib_b = try b.iadd(t_u32, t_base_b, try b.iadd(t_u32, try b.imul(t_u32, lr, k_div2), try b.shl(t_u32, half2, c_3)));
    const w_nib_u32_base = try b.shr(t_u32, nib_b, c_2);
    const sc_b = try b.iadd(t_u32, t_base_b, try b.imul(t_u32, mi_val, k_div2));
    const w_sc_u16_base = try b.iadd(t_u32, try b.shr(t_u32, sc_b, c_1), try b.imul(t_u32, lr, k_div32));

    // X loader (only threads tid < 64 cover 32 tokens x 2 halves!)
    const tid_lt_64 = try b.ult(t_bool, tid, c_64);
    const gn_load = try b.iadd(t_u32, j0, row64);
    const gn_ok = try b.land(t_bool, tid_lt_64, try b.ult(t_bool, gn_load, job_cnt));
    // Pre-read lds_pairs[row64] when tid < 64
    const row_clamp = try b.band(t_u32, row64, c_31);
    const p_lp_r = b.id();
    const my_pair = b.id();
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_u32, p_lp_r, v_lds_p, row_clamp });
    try b.emit(&b.body, Op.Load, &.{ t_u32, my_pair, p_lp_r });
    const my_x_row = if (is_down) my_pair else try b.shr(t_u32, my_pair, c_3);
    const x_row_u32_base = try b.iadd(t_u32, try b.imul(t_u32, my_x_row, k_div2), try b.shl(t_u32, half2, c_3));

    // 4 Wave32 subgroups: sg = 0..3 -> each owns 16_m x 32_n (acc0 for n=0..15, acc1 for n=16..31)
    const sg = try b.shr(t_u32, tid, c_5);
    const lane = try b.band(t_u32, tid, c_31);
    const sg_m0 = try b.shl(t_u32, sg, c_4); // sg * 16
    const sg_lds_c_base = try b.shl(t_u32, sg, c_8); // sg * 256

    const lds_b_k0 = try b.shl(t_u32, sg_m0, c_5); // sg * 512
    const lds_b_k1 = try b.iadd(t_u32, lds_b_k0, c_16);
    const c_528 = b.id();
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_528, 528 });

    // K-loop
    const lbl_loop_hdr = b.id();
    const lbl_loop_body = b.id();
    const lbl_loop_cont = b.id();
    const lbl_loop_exit = b.id();
    const phi_k = b.id();
    const phi_c0 = b.id();
    const phi_c1 = b.id();
    const next_k = b.id();
    const next_c0 = b.id();
    const next_c1 = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_loop_hdr});
    try b.emit(&b.body, Op.Label, &.{lbl_loop_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_k, c_0, lbl_p_m, next_k, lbl_loop_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_matC, phi_c0, c_matC_zero, lbl_p_m, next_c0, lbl_loop_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_matC, phi_c1, c_matC_zero, lbl_p_m, next_c1, lbl_loop_cont });
    const k_cond = try b.ult(t_bool, phi_k, K_val);
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_loop_exit, lbl_loop_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ k_cond, lbl_loop_body, lbl_loop_exit });

    try b.emit(&b.body, Op.Label, &.{lbl_loop_body});

    // 1. Load & dequant IRON INT4 W[64 x 32] -> lds_W
    const lbl_w_t = b.id();
    const lbl_w_e = b.id();
    const lbl_w_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_w_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ gm_ok, lbl_w_t, lbl_w_e });
    try b.emit(&b.body, Op.Label, &.{lbl_w_t});
    {
        const k_blk = try b.shr(t_u32, phi_k, c_5);
        const sc_idx = try b.iadd(t_u32, w_sc_u16_base, k_blk);
        const p_sc = b.id();
        const sc_u16 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_u16, p_sc, p_w_u16_buf, c_0, sc_idx });
        try b.emit(&b.body, Op.Load, &.{ t_u16, sc_u16, p_sc, 2, 2 });
        const sc_f32 = try b.bitcast(t_f32, try b.shl(t_u32, try b.uconv(t_u32, sc_u16), c_16));

        const w_idx0 = try b.iadd(t_u32, w_nib_u32_base, try b.shr(t_u32, phi_k, c_3));
        const w_idx1 = try b.iadd(t_u32, w_idx0, c_1);
        const w0 = try loadU32(&b, t_p_u32, t_u32, p_w_u32_buf, c_0, w_idx0);
        const w1 = try loadU32(&b, t_p_u32, t_u32, p_w_u32_buf, c_0, w_idx1);
        const shifts = [8]u32{ c_0, c_4, c_8, c_12, c_16, c_20, c_24, c_28 };
        const ws = [2]u32{ w0, w1 };
        for (0..2) |wi| {
            for (0..8) |ni| {
                const ej: u32 = @intCast(wi * 8 + ni);
                const sh = if (ni == 0) ws[wi] else try b.shr(t_u32, ws[wi], shifts[ni]);
                const nf = try b.u2f(t_f32, try b.band(t_u32, sh, c_15));
                const vf16 = try b.fconv(t_f16, try b.fmul(t_f32, try b.fsub(t_f32, nf, c_f32_8), sc_f32));
                const jc = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, jc, ej });
                const di = if (ej == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, jc);
                const pd = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd, v_lds_w, di });
                try b.emit(&b.body, Op.Store, &.{ pd, vf16 });
            }
        }
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_w_m});
    try b.emit(&b.body, Op.Label, &.{lbl_w_e});
    for (0..16) |ej| {
        const jc = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, jc, @intCast(ej) });
        const di = if (ej == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, jc);
        const pd = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd, v_lds_w, di });
        try b.emit(&b.body, Op.Store, &.{ pd, c_f16_zero });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_w_m});
    try b.emit(&b.body, Op.Label, &.{lbl_w_m});

    // 2. Load X[32 x 32] f16 -> lds_X (threads 0..63)
    const lbl_x_guard = b.id();
    const lbl_x_done = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_x_done, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ tid_lt_64, lbl_x_guard, lbl_x_done });
    try b.emit(&b.body, Op.Label, &.{lbl_x_guard});
    {
        const lbl_x_t = b.id();
        const lbl_x_e = b.id();
        const lbl_x_m = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_x_m, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ gn_ok, lbl_x_t, lbl_x_e });
        try b.emit(&b.body, Op.Label, &.{lbl_x_t});
        const x_idx0 = try b.iadd(t_u32, x_row_u32_base, try b.shr(t_u32, phi_k, c_1));
        for (0..8) |xi| {
            const xic = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, xic, @intCast(xi) });
            const ix = if (xi == 0) x_idx0 else try b.iadd(t_u32, x_idx0, xic);
            const xu = try loadU32(&b, t_p_u32, t_u32, p_x_u32_buf, c_0, ix);
            const xv2 = try b.bitcast(t_v2f16, xu);
            const xf0 = b.id();
            const xf1 = b.id();
            try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, xf0, xv2, 0 });
            try b.emit(&b.body, Op.CompositeExtract, &.{ t_f16, xf1, xv2, 1 });
            const j0c = b.id();
            const j1c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, j0c, @intCast(xi * 2) });
            try b.emit(&b.types, Op.Constant, &.{ t_u32, j1c, @intCast(xi * 2 + 1) });
            const d0 = if (xi == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, j0c);
            const d1 = try b.iadd(t_u32, lds_row_base, j1c);
            const pd0 = b.id();
            const pd1 = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd0, v_lds_x, d0 });
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd1, v_lds_x, d1 });
            try b.emit(&b.body, Op.Store, &.{ pd0, xf0 });
            try b.emit(&b.body, Op.Store, &.{ pd1, xf1 });
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_x_m});
        try b.emit(&b.body, Op.Label, &.{lbl_x_e});
        for (0..16) |ej| {
            const jc = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, jc, @intCast(ej) });
            const di = if (ej == 0) lds_row_base else try b.iadd(t_u32, lds_row_base, jc);
            const pd = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pd, v_lds_x, di });
            try b.emit(&b.body, Op.Store, &.{ pd, c_f16_zero });
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_x_m});
        try b.emit(&b.body, Op.Label, &.{lbl_x_m});
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_x_done});
    try b.emit(&b.body, Op.Label, &.{lbl_x_done});

    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // 3. WMMA: 2 N-tiles (0..15, 16..31) x 2 K-substeps (0, 16)
    const loadMat = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_m: u32, lds_v: u32, idx_v: u32, rm: u32, st: u32) !u32 {
            const p = bb.id();
            const m = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, lds_v, idx_v });
            try bb.emit(&bb.body, Op.CooperativeMatrixLoadKHR, &.{ t_m, m, p, rm, st });
            return m;
        }
    }.go;

    const a0_0 = try loadMat(&b, t_p_wg_f16, t_matA, v_lds_x, c_0, c_0, c_32);
    const a1_0 = try loadMat(&b, t_p_wg_f16, t_matA, v_lds_x, c_512, c_0, c_32);
    const b_0 = try loadMat(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b_k0, c_1, c_32);
    const mc0 = b.id();
    const mc1 = b.id();
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, mc0, a0_0, b_0, phi_c0 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, mc1, a1_0, b_0, phi_c1 });

    const a0_1 = try loadMat(&b, t_p_wg_f16, t_matA, v_lds_x, c_16, c_0, c_32);
    const a1_1 = try loadMat(&b, t_p_wg_f16, t_matA, v_lds_x, c_528, c_0, c_32);
    const b_1 = try loadMat(&b, t_p_wg_f16, t_matB, v_lds_w, lds_b_k1, c_1, c_32);
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, next_c0, a0_1, b_1, mc0 });
    try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, next_c1, a1_1, b_1, mc1 });

    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    try b.emit(&b.body, Op.Branch, &.{lbl_loop_cont});

    try b.emit(&b.body, Op.Label, &.{lbl_loop_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_k, phi_k, c_32 });
    try b.emit(&b.body, Op.Branch, &.{lbl_loop_hdr});

    // Epilogue: 2 16x16 tiles (n=0..15 and n=16..31) -> scatter to Y[pair_idx * M + out_m]
    try b.emit(&b.body, Op.Label, &.{lbl_loop_exit});
    const p_sg_c = b.id();
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_sg_c, v_lds_c, sg_lds_c_base });
    const lane_c = try b.band(t_u32, lane, c_15);
    const lane_r0 = try b.shr(t_u32, lane, c_4);
    const out_m = try b.iadd(t_u32, try b.iadd(t_u32, m0, sg_m0), lane_c);
    const m_ok = try b.ult(t_bool, out_m, M_val);

    const qmats = [2]u32{ phi_c0, phi_c1 };
    const qns = [2]u32{ 0, 16 };
    for (0..2) |qi| {
        try b.emit(&b.body, Op.CooperativeMatrixStoreKHR, &.{ p_sg_c, qmats[qi], c_0, c_16 });
        try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
        const qnc = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, qnc, qns[qi] });
        for (0..8) |st| {
            const stc = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, stc, @intCast(st * 2) });
            const lr_q = if (st == 0) lane_r0 else try b.iadd(t_u32, lane_r0, stc);
            const loc_n = try b.iadd(t_u32, qnc, lr_q);
            const out_j = try b.iadd(t_u32, j0, loc_n);
            const both_ok = try b.land(t_bool, try b.ult(t_bool, out_j, job_cnt), m_ok);

            const lbl_st_t = b.id();
            const lbl_st_m = b.id();
            try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_st_m, 0 });
            try b.emit(&b.body, Op.BranchConditional, &.{ both_ok, lbl_st_t, lbl_st_m });
            try b.emit(&b.body, Op.Label, &.{lbl_st_t});
            {
                const c_idx = try b.iadd(t_u32, sg_lds_c_base, try b.iadd(t_u32, try b.shl(t_u32, lr_q, c_4), lane_c));
                const p_lc = b.id();
                const val = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, p_lc, v_lds_c, c_idx });
                try b.emit(&b.body, Op.Load, &.{ t_f32, val, p_lc });

                const p_lp = b.id();
                const out_pair = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_u32, p_lp, v_lds_p, loc_n });
                try b.emit(&b.body, Op.Load, &.{ t_u32, out_pair, p_lp });

                const y_idx = try b.iadd(t_u32, try b.imul(t_u32, out_pair, M_val), out_m);
                const p_y = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, p_y, p_y_f32_buf, c_0, y_idx });
                try b.emit(&b.body, Op.Store, &.{ p_y, val, 2, 4 });
            }
            try b.emit(&b.body, Op.Branch, &.{lbl_st_m});
            try b.emit(&b.body, Op.Label, &.{lbl_st_m});
        }
        if (qi == 0) try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    }

    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit GPU SwiGLU kernel: `mid_f16[pair * exp_ff + c] = f16(silu(gu[pair * 2*exp_ff + c]) * gu[pair * 2*exp_ff + exp_ff + c])`.
pub fn emitMoeSwigluF16(allocator: std.mem.Allocator) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    const glsl_ext = b.id();
    try b.emitStr(&b.ext_inst, Op.ExtInstImport, &.{glsl_ext}, "GLSL.std.450", &.{});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_f32_1 = b.id();
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_0, 0 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_1, 1 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_2, 2 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_3, 3 });
    const f1: f32 = 1.0;
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_1, @bitCast(f1) });

    // Buffers: f32 (gu) & f16 (mid)
    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_r_f16 = b.id();
    const t_s_f16 = b.id();
    const t_p_s_f16 = b.id();
    const t_p_f16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f16, t_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f16, t_r_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f16, SC.PhysicalStorageBuffer, t_s_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f16, SC.PhysicalStorageBuffer, t_f16 });

    // PushConstants
    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 0, Dec.Offset, 0 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 1, Dec.Offset, 8 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 2, Dec.Offset, 16 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 3, Dec.Offset, 20 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const v_gid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_gid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_gid, Dec.BuiltIn, BI.GlobalInvocationId });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_gid, v_pc });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 256, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    try b.emit(&b.body, Op.Label, &.{b.id()});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const gu_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const mid_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const total_pairs = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_2);
    const exp_ff = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);

    const gid_v = b.id();
    const gx = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, gid_v, v_gid });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, gx, gid_v, 0 });

    const tot_elems = try b.imul(t_u32, total_pairs, exp_ff);
    const ok = try b.ult(t_bool, gx, tot_elems);
    const lbl_t = b.id();
    const lbl_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ ok, lbl_t, lbl_m });
    try b.emit(&b.body, Op.Label, &.{lbl_t});
    {
        const p_gu = b.id();
        const p_mid = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_gu, gu_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f16, p_mid, mid_addr });

        const pair = try b.udiv(t_u32, gx, exp_ff);
        const col = try b.umod(t_u32, gx, exp_ff);
        const row2 = try b.shl(t_u32, exp_ff, c_1);
        const g_idx = try b.iadd(t_u32, try b.imul(t_u32, pair, row2), col);
        const u_idx = try b.iadd(t_u32, g_idx, exp_ff);

        const pg = b.id();
        const pu = b.id();
        const gv = b.id();
        const uv = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pg, p_gu, c_0, g_idx });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pu, p_gu, c_0, u_idx });
        try b.emit(&b.body, Op.Load, &.{ t_f32, gv, pg, 2, 4 });
        try b.emit(&b.body, Op.Load, &.{ t_f32, uv, pu, 2, 4 });

        const neg_g = try b.fneg(t_f32, gv);
        const exp_ng = b.id();
        try b.emit(&b.body, Op.ExtInst, &.{ t_f32, exp_ng, glsl_ext, 27, neg_g });
        const denom = try b.fadd(t_f32, c_f32_1, exp_ng);
        const silu_g = try b.fdiv(t_f32, gv, denom);
        const res = try b.fmul(t_f32, silu_g, uv);
        const res16 = try b.fconv(t_f16, res);

        const pm = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f16, pm, p_mid, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ pm, res16, 2, 2 });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_m});
    try b.emit(&b.body, Op.Label, &.{lbl_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit GPU weighted reduce: `bout[tok * hidden + col] = sum_{s=0..7} slot_w[tok*8 + s] * dn[(tok*8 + s)*hidden + col]`.
pub fn emitMoeReduceAdd(allocator: std.mem.Allocator) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_f32_0 = b.id();
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_0, 0 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_1, 1 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_2, 2 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_3, 3 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_4, 4 });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_f32, c_f32_0 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 0, Dec.Offset, 0 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 1, Dec.Offset, 8 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 2, Dec.Offset, 16 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 3, Dec.Offset, 24 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 4, Dec.Offset, 28 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const v_gid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_gid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_gid, Dec.BuiltIn, BI.GlobalInvocationId });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_gid, v_pc });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 256, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    try b.emit(&b.body, Op.Label, &.{b.id()});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const dn_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const sw_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const bo_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const N_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const H_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_4);

    const gid_v = b.id();
    const gx = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, gid_v, v_gid });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, gx, gid_v, 0 });

    const ok = try b.ult(t_bool, gx, try b.imul(t_u32, N_val, H_val));
    const lbl_t = b.id();
    const lbl_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ ok, lbl_t, lbl_m });
    try b.emit(&b.body, Op.Label, &.{lbl_t});
    {
        const p_dn = b.id();
        const p_sw = b.id();
        const p_bo = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_dn, dn_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_sw, sw_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_bo, bo_addr });

        const tok = try b.udiv(t_u32, gx, H_val);
        const col = try b.umod(t_u32, gx, H_val);
        const pbase = try b.shl(t_u32, tok, c_3); // tok * 8
        var acc = c_f32_0;
        for (0..8) |s| {
            const sc = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, sc, @intCast(s) });
            const pair = if (s == 0) pbase else try b.iadd(t_u32, pbase, sc);
            const pw = b.id();
            const wv = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pw, p_sw, c_0, pair });
            try b.emit(&b.body, Op.Load, &.{ t_f32, wv, pw, 2, 4 });

            const di = try b.iadd(t_u32, try b.imul(t_u32, pair, H_val), col);
            const pd = b.id();
            const dv = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pd, p_dn, c_0, di });
            try b.emit(&b.body, Op.Load, &.{ t_f32, dv, pd, 2, 4 });

            const prod = try b.fmul(t_f32, wv, dv);
            acc = if (s == 0) prod else try b.fadd(t_f32, acc, prod);
        }
        const po = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, po, p_bo, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ po, acc, 2, 4 });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_m});
    try b.emit(&b.body, Op.Label, &.{lbl_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit GPU HC SiLU kernel:
///   `lo_f16[t * 256 + i] = f16(silu(lo_f32[t * n_down + i] * 0.25))`
///   and when `extract_inj != 0` and `i < 4`: `inj_f32[t * 4 + i] = lo_f32[t * n_down + 256 + i]`.
pub fn emitHcSiluF16(allocator: std.mem.Allocator) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    const glsl_ext = b.id();
    try b.emitStr(&b.ext_inst, Op.ExtInstImport, &.{glsl_ext}, "GLSL.std.450", &.{});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_8 = b.id();
    const c_255 = b.id();
    const c_256 = b.id();
    const c_f32_1 = b.id();
    const c_f32_q = b.id();
    for ([_][2]u32{
        .{ c_0, 0 }, .{ c_1, 1 }, .{ c_2, 2 }, .{ c_3, 3 },
        .{ c_4, 4 }, .{ c_5, 5 }, .{ c_8, 8 }, .{ c_255, 255 }, .{ c_256, 256 },
    }) |cp| try b.emit(&b.types, Op.Constant, &.{ t_u32, cp[0], cp[1] });
    const f1: f32 = 1.0;
    const fq: f32 = 0.25;
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_1, @bitCast(f1) });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_q, @bitCast(fq) });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_r_f16 = b.id();
    const t_s_f16 = b.id();
    const t_p_s_f16 = b.id();
    const t_p_f16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f16, t_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f16, t_r_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f16, SC.PhysicalStorageBuffer, t_s_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f16, SC.PhysicalStorageBuffer, t_f16 });

    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    for ([_]u32{ 0, 8, 16, 24, 28, 32, 36 }, 0..) |off, i| try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, @intCast(i), Dec.Offset, off });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const v_gid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_gid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_gid, Dec.BuiltIn, BI.GlobalInvocationId });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_gid, v_pc });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 256, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    try b.emit(&b.body, Op.Label, &.{b.id()});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const lo32_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const lo16_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const inj_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const N_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const n_down = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_4);
    const ext_inj = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_5);

    const gid_v = b.id();
    const gx = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, gid_v, v_gid });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, gx, gid_v, 0 });

    const tot = try b.shl(t_u32, N_val, c_8); // N * 256
    const ok = try b.ult(t_bool, gx, tot);
    const lbl_t = b.id();
    const lbl_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ ok, lbl_t, lbl_m });
    try b.emit(&b.body, Op.Label, &.{lbl_t});
    {
        const p_lo32 = b.id();
        const p_lo16 = b.id();
        const p_inj = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_lo32, lo32_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f16, p_lo16, lo16_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_inj, inj_addr });

        const tok = try b.shr(t_u32, gx, c_8);
        const col = try b.band(t_u32, gx, c_255);
        const src_idx = try b.iadd(t_u32, try b.imul(t_u32, tok, n_down), col);
        const ps = b.id();
        const sv = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, ps, p_lo32, c_0, src_idx });
        try b.emit(&b.body, Op.Load, &.{ t_f32, sv, ps, 2, 4 });

        const xq = try b.fmul(t_f32, sv, c_f32_q);
        const neg_x = try b.fneg(t_f32, xq);
        const exp_nx = b.id();
        try b.emit(&b.body, Op.ExtInst, &.{ t_f32, exp_nx, glsl_ext, 27, neg_x });
        const out_f = try b.fdiv(t_f32, xq, try b.fadd(t_f32, c_f32_1, exp_nx));
        const out_h = try b.fconv(t_f16, out_f);
        const pd = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f16, pd, p_lo16, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ pd, out_h, 2, 2 });

        // Copy inject[tok][col] when ext_inj != 0 and col < 4
        const do_inj = try b.land(t_bool, try b.ult(t_bool, c_0, ext_inj), try b.ult(t_bool, col, c_4));
        const lbl_it = b.id();
        const lbl_im = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_im, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ do_inj, lbl_it, lbl_im });
        try b.emit(&b.body, Op.Label, &.{lbl_it});
        {
            const ij_src = try b.iadd(t_u32, try b.imul(t_u32, tok, n_down), try b.iadd(t_u32, c_256, col));
            const pis = b.id();
            const ijv = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pis, p_lo32, c_0, ij_src });
            try b.emit(&b.body, Op.Load, &.{ t_f32, ijv, pis, 2, 4 });

            const ij_dst = try b.iadd(t_u32, try b.shl(t_u32, tok, c_2), col);
            const pid = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pid, p_inj, c_0, ij_dst });
            try b.emit(&b.body, Op.Store, &.{ pid, ijv, 2, 4 });
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_im});
        try b.emit(&b.body, Op.Label, &.{lbl_im});
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_m});
    try b.emit(&b.body, Op.Label, &.{lbl_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit GPU HC OutMix kernel:
///   `cur_f32[t * hidden + col] = 0.25 * sum_{ch=0..3} (f32(xn_f16[t*4*hidden + ch*hidden + col]) * sigmoid(gate_f32[...]))`.
pub fn emitHcOutMix(allocator: std.mem.Allocator) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    const glsl_ext = b.id();
    try b.emitStr(&b.ext_inst, Op.ExtInstImport, &.{glsl_ext}, "GLSL.std.450", &.{});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_f32_1 = b.id();
    const c_f32_q = b.id();
    for ([_][2]u32{ .{ c_0, 0 }, .{ c_1, 1 }, .{ c_2, 2 }, .{ c_3, 3 }, .{ c_4, 4 } }) |cp|
        try b.emit(&b.types, Op.Constant, &.{ t_u32, cp[0], cp[1] });
    const f1: f32 = 1.0;
    const fq: f32 = 0.25;
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_1, @bitCast(f1) });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_q, @bitCast(fq) });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_r_f16 = b.id();
    const t_s_f16 = b.id();
    const t_p_s_f16 = b.id();
    const t_p_f16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f16, t_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f16, t_r_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f16, SC.PhysicalStorageBuffer, t_s_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f16, SC.PhysicalStorageBuffer, t_f16 });

    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    for ([_]u32{ 0, 8, 16, 24, 28 }, 0..) |off, i| try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, @intCast(i), Dec.Offset, off });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const v_gid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_gid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_gid, Dec.BuiltIn, BI.GlobalInvocationId });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_gid, v_pc });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 256, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    try b.emit(&b.body, Op.Label, &.{b.id()});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const xn_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const gate_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const cur_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const N_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const H_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_4);

    const gid_v = b.id();
    const gx = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, gid_v, v_gid });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, gx, gid_v, 0 });

    const ok = try b.ult(t_bool, gx, try b.imul(t_u32, N_val, H_val));
    const lbl_t = b.id();
    const lbl_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ ok, lbl_t, lbl_m });
    try b.emit(&b.body, Op.Label, &.{lbl_t});
    {
        const p_xn = b.id();
        const p_gt = b.id();
        const p_cur = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f16, p_xn, xn_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_gt, gate_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_cur, cur_addr });

        const tok = try b.udiv(t_u32, gx, H_val);
        const col = try b.umod(t_u32, gx, H_val);
        const hc_dim = try b.shl(t_u32, H_val, c_2); // 4 * H
        const base0 = try b.iadd(t_u32, try b.imul(t_u32, tok, hc_dim), col);

        var acc: u32 = 0;
        const ch_cs = [4]u32{ c_0, c_1, c_2, c_3 };
        for (0..4) |ch| {
            const idx = if (ch == 0) base0 else try b.iadd(t_u32, base0, try b.imul(t_u32, ch_cs[ch], H_val));
            const px = b.id();
            const pg = b.id();
            const xh = b.id();
            const gv = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_f16, px, p_xn, c_0, idx });
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pg, p_gt, c_0, idx });
            try b.emit(&b.body, Op.Load, &.{ t_f16, xh, px, 2, 2 });
            try b.emit(&b.body, Op.Load, &.{ t_f32, gv, pg, 2, 4 });
            const xf = try b.fconv(t_f32, xh);

            const ng = try b.fneg(t_f32, gv);
            const eg = b.id();
            try b.emit(&b.body, Op.ExtInst, &.{ t_f32, eg, glsl_ext, 27, ng });
            const sig = try b.fdiv(t_f32, c_f32_1, try b.fadd(t_f32, c_f32_1, eg));
            const prod = try b.fmul(t_f32, xf, sig);
            acc = if (ch == 0) prod else try b.fadd(t_f32, acc, prod);
        }
        const scaled = try b.fmul(t_f32, acc, c_f32_q);
        const pc_out = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pc_out, p_cur, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ pc_out, scaled, 2, 4 });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_m});
    try b.emit(&b.body, Op.Label, &.{lbl_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit SPIR-V 1.6 RDNA 3.5 WMMA (`16x16x16`) causal GQA 8:1 prefill flash-attention kernel.
///
/// Workgroup geometry:
///   - Dispatch: `(n_kv_heads = 2, ceil(n / 4), 1)` (`wgx = kvh`, `wgy = qb`)
///   - LocalSize: `(64, 1, 1)` = 2 Wave32 subgroups (`QB = 4` tokens x `8` Q-heads = `32` query rows)
///   - `TK = 32`, `HD = 256`, `54 KB` LDS (`O_lds` 32 KB + `KV_lds` 16 KB + `S_lds` 4 KB + `P_lds` 2 KB)
///   - `kv_mode = 0`: `F16` KV (`kk_addr`, `kv_addr` are `f16[pos][512]`)
///   - `kv_mode = 1`: `Q8_32` KV (`kk_addr`, `kv_addr` are `i8[pos][512]`; `kk_sc_addr`, `kv_sc_addr` are `f16[pos][16]`)
pub fn emitFlashAttnPrefill(allocator: std.mem.Allocator, kv_mode: u32) ![]u32 {
    if (kv_mode > 1) return error.UnsupportedKvMode;
    const is_q8 = (kv_mode == 1);

    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    // Capabilities & extensions
    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int8});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer8BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.caps, Op.Capability, &.{Cap.CooperativeMatrixKHR});

    try b.emitStr(&b.exts, Op.Extension, &.{}, "SPV_KHR_cooperative_matrix", &.{});
    const glsl_ext = b.id();
    try b.emitStr(&b.ext_inst, Op.ExtInstImport, &.{glsl_ext}, "GLSL.std.450", &.{});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    // Types
    const t_void = b.id();
    const t_bool = b.id();
    const t_i32 = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_v2f16 = b.id();
    const t_fn = b.id();

    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_i32, 32, 1 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v2f16, t_f16, 2 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    // u32 constants
    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_6 = b.id();
    const c_7 = b.id();
    const c_8 = b.id();
    const c_9 = b.id();
    const c_12 = b.id();
    const c_16 = b.id();
    const c_24 = b.id();
    const c_31 = b.id();
    const c_32 = b.id();
    const c_64 = b.id();
    const c_128 = b.id();
    const c_256 = b.id();
    const c_512 = b.id();
    const c_1024 = b.id();
    const c_4096 = b.id();
    const c_8192 = b.id();
    const c_barrier_sem = b.id();

    const cps = [_][2]u32{
        .{ c_0, 0 },        .{ c_1, 1 },        .{ c_2, 2 },        .{ c_3, 3 },
        .{ c_4, 4 },        .{ c_5, 5 },        .{ c_6, 6 },        .{ c_7, 7 },
        .{ c_8, 8 },        .{ c_9, 9 },        .{ c_12, 12 },      .{ c_16, 16 },
        .{ c_24, 24 },      .{ c_31, 31 },      .{ c_32, 32 },      .{ c_64, 64 },
        .{ c_128, 128 },    .{ c_256, 256 },    .{ c_512, 512 },    .{ c_1024, 1024 },
        .{ c_4096, 4096 },  .{ c_8192, 8192 },  .{ c_barrier_sem, 0x108 },
    };
    for (cps) |cp| try b.emit(&b.types, Op.Constant, &.{ t_u32, cp[0], cp[1] });

    // f32 & f16 constants
    const c_f32_0 = b.id();
    const c_f32_1 = b.id();
    const c_f32_ninf = b.id();
    const c_f32_neg1e30 = b.id();
    const c_f32_neg1000 = b.id();
    const c_f32_log2e = b.id();
    const c_f16_zero = b.id();
    try b.emit(&b.types, Op.ConstantNull, &.{ t_f32, c_f32_0 });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_1, @bitCast(@as(f32, 1.0)) });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_ninf, @as(u32, 0xFF800000) });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_neg1e30, @bitCast(@as(f32, -1.0e30)) });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_neg1000, @bitCast(@as(f32, -1000.0)) });
    try b.emit(&b.types, Op.Constant, &.{ t_f32, c_f32_log2e, @bitCast(@as(f32, 1.4426950408889634)) });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_f16, c_f16_zero });

    // Cooperative Matrix types (Scope=Subgroup(3), 16x16)
    const t_matA = b.id();
    const t_matB = b.id();
    const t_matC = b.id();
    const c_matC_zero = b.id();
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matA, t_f16, c_3, c_16, c_16, c_0 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matB, t_f16, c_3, c_16, c_16, c_1 });
    try b.emit(&b.types, Op.TypeCooperativeMatrixKHR, &.{ t_matC, t_f32, c_3, c_16, c_16, c_2 });
    try b.emit(&b.types, Op.ConstantNull, &.{ t_matC, c_matC_zero });

    // PhysicalStorageBuffer runtime-array structs (f32, u32, f16)
    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_r_u32 = b.id();
    const t_s_u32 = b.id();
    const t_p_s_u32 = b.id();
    const t_p_u32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_u32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_u32, t_r_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_u32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_u32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_u32, SC.PhysicalStorageBuffer, t_s_u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_u32, SC.PhysicalStorageBuffer, t_u32 });

    const t_r_f16 = b.id();
    const t_s_f16 = b.id();
    const t_p_s_f16 = b.id();
    const t_p_f16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f16, t_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f16, t_r_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f16, SC.PhysicalStorageBuffer, t_s_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f16, SC.PhysicalStorageBuffer, t_f16 });

    // PushConstant struct matching FlashAttnPushConstants (72 bytes)
    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const t_p_pc_f32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u64, t_u64, t_u64, t_u64, t_u32, t_u32, t_f32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    for ([_]u32{ 0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68 }, 0..) |off, mi| {
        try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, @intCast(mi), Dec.Offset, off });
    }
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_f32, SC.PushConstant, t_f32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    // BuiltIns: WorkgroupId, LocalInvocationIndex
    const t_p_in_v3u32 = b.id();
    const t_p_in_u32 = b.id();
    const v_wgid = b.id();
    const v_tid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_u32, SC.Input, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_wgid, SC.Input });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_u32, v_tid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_wgid, Dec.BuiltIn, BI.WorkgroupId });
    try b.emit(&b.decor, Op.Decorate, &.{ v_tid, Dec.BuiltIn, BI.LocalInvocationIndex });

    // Workgroup LDS arrays (54 KB total: 32 + 16 + 4 + 2 KB)
    const t_arr_8192_f32 = b.id();
    const t_arr_8192_f16 = b.id();
    const t_arr_1024_f32 = b.id();
    const t_arr_1024_f16 = b.id();
    const t_p_wg_arr_o = b.id();
    const t_p_wg_arr_kv = b.id();
    const t_p_wg_arr_s = b.id();
    const t_p_wg_arr_p = b.id();
    const t_p_wg_f32 = b.id();
    const t_p_wg_f16 = b.id();
    const v_lds_o = b.id();
    const v_lds_kv = b.id();
    const v_lds_s = b.id();
    const v_lds_p = b.id();

    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_8192_f32, t_f32, c_8192 });
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_8192_f16, t_f16, c_8192 });
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_1024_f32, t_f32, c_1024 });
    try b.emit(&b.types, Op.TypeArray, &.{ t_arr_1024_f16, t_f16, c_1024 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_o, SC.Workgroup, t_arr_8192_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_kv, SC.Workgroup, t_arr_8192_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_s, SC.Workgroup, t_arr_1024_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_arr_p, SC.Workgroup, t_arr_1024_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f32, SC.Workgroup, t_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_wg_f16, SC.Workgroup, t_f16 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_o, v_lds_o, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_kv, v_lds_kv, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_s, v_lds_s, SC.Workgroup });
    try b.emit(&b.types, Op.Variable, &.{ t_p_wg_arr_p, v_lds_p, SC.Workgroup });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_wgid, v_tid, v_pc, v_lds_o, v_lds_kv, v_lds_s, v_lds_p });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 64, 1, 1 });

    // =========================================================================
    // Function body: main()
    // =========================================================================
    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    const lbl_entry = b.id();
    try b.emit(&b.body, Op.Label, &.{lbl_entry});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const q_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const g_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const kk_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const kv_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_3);
    const mo_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_4);
    const kk_sc_addr = if (is_q8) try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_5) else 0;
    const kv_sc_addr = if (is_q8) try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_6) else 0;
    const n_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_7);
    const pos0_val = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_8);
    const invs_val = try loadPc(&b, t_p_pc_f32, t_f32, v_pc, c_9);

    const p_q_buf = b.id();
    const p_g_buf = b.id();
    const p_kk_buf = b.id();
    const p_kv_buf = b.id();
    const p_mo_buf = b.id();
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_q_buf, q_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_g_buf, g_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_kk_buf, kk_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_u32, p_kv_buf, kv_addr });
    try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_mo_buf, mo_addr });

    var p_kk_sc_buf: u32 = 0;
    var p_kv_sc_buf: u32 = 0;
    if (is_q8) {
        p_kk_sc_buf = b.id();
        p_kv_sc_buf = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f16, p_kk_sc_buf, kk_sc_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f16, p_kv_sc_buf, kv_sc_addr });
    }

    const wgid = b.id();
    const tid = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, wgid, v_wgid });
    try b.emit(&b.body, Op.Load, &.{ t_u32, tid, v_tid });
    const kvh = b.id();
    const qb = b.id();
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, kvh, wgid, 0 });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, qb, wgid, 1 });

    const wave = try b.shr(t_u32, tid, c_5); // 0 or 1
    const lane = try b.band(t_u32, tid, c_31); // 0..31
    const t0_wg = try b.shl(t_u32, qb, c_2); // qb * 4
    const last_t = try b.ext2(t_u32, glsl_ext, GLSL.UMin, try b.iadd(t_u32, t0_wg, c_4), n_val);
    const max_len = try b.iadd(t_u32, pos0_val, last_t);
    const q_scale = try b.fmul(t_f32, invs_val, c_f32_log2e);

    const wave_lds_s_base = try b.shl(t_u32, wave, c_9); // wave * 512
    const wave_lds_o_base = try b.shl(t_u32, wave, c_12); // wave * 4096
    const lane_lt_16 = try b.ult(t_bool, lane, c_16);
    const lane_div_8 = try b.shr(t_u32, lane, c_3);
    const kvh_x8 = try b.shl(t_u32, kvh, c_3);

    // Precompute softmax row parameters (owned by lane < 16)
    const my_row = try b.iadd(t_u32, try b.shl(t_u32, wave, c_4), lane);
    const my_qi = try b.shr(t_u32, my_row, c_3);
    const my_t = try b.iadd(t_u32, t0_wg, my_qi);
    const my_row_ok = try b.ult(t_bool, my_t, n_val);
    const my_last_key = try b.iadd(t_u32, pos0_val, my_t);
    const my_s_row_base = try b.iadd(t_u32, wave_lds_s_base, try b.shl(t_u32, lane, c_5));

    // =========================================================================
    // Pre-loop: Cooperatively load Q[32, 256] (pre-scaled by invs * LOG2E) -> KV_lds
    // =========================================================================
    const lbl_q_hdr = b.id();
    const lbl_q_body = b.id();
    const lbl_q_cont = b.id();
    const lbl_q_exit = b.id();
    const phi_q_pass = b.id();
    const next_q_pass = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_q_hdr});
    try b.emit(&b.body, Op.Label, &.{lbl_q_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_q_pass, c_0, lbl_entry, next_q_pass, lbl_q_cont });
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_q_exit, lbl_q_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_q_pass, c_16), lbl_q_body, lbl_q_exit });

    try b.emit(&b.body, Op.Label, &.{lbl_q_body});
    {
        const q_r = try b.iadd(t_u32, try b.shl(t_u32, phi_q_pass, c_1), wave);
        const q_qi = try b.shr(t_u32, q_r, c_3);
        const q_hg = try b.band(t_u32, q_r, c_7);
        const q_t = try b.iadd(t_u32, t0_wg, q_qi);
        const q_h = try b.iadd(t_u32, kvh_x8, q_hg);
        const q_ok = try b.ult(t_bool, q_t, n_val);
        const q_lds_base = try b.iadd(t_u32, try b.shl(t_u32, q_r, c_8), lane);

        const lbl_qt = b.id();
        const lbl_qe = b.id();
        const lbl_qm = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_qm, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ q_ok, lbl_qt, lbl_qe });

        try b.emit(&b.body, Op.Label, &.{lbl_qt});
        {
            const q_glob_base = try b.iadd(t_u32, try b.iadd(t_u32, try b.shl(t_u32, q_t, c_12), try b.shl(t_u32, q_h, c_8)), lane);
            for (0..8) |k| {
                const off_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, off_c, @intCast(k * 32) });
                const g_idx = if (k == 0) q_glob_base else try b.iadd(t_u32, q_glob_base, off_c);
                const l_idx = if (k == 0) q_lds_base else try b.iadd(t_u32, q_lds_base, off_c);
                const pq = b.id();
                const qv = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pq, p_q_buf, c_0, g_idx });
                try b.emit(&b.body, Op.Load, &.{ t_f32, qv, pq, 2, 4 });
                const qh = try b.fconv(t_f16, try b.fmul(t_f32, qv, q_scale));
                const pl = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pl, v_lds_kv, l_idx });
                try b.emit(&b.body, Op.Store, &.{ pl, qh });
            }
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_qm});

        try b.emit(&b.body, Op.Label, &.{lbl_qe});
        for (0..8) |k| {
            const off_c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, off_c, @intCast(k * 32) });
            const l_idx = if (k == 0) q_lds_base else try b.iadd(t_u32, q_lds_base, off_c);
            const pl = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pl, v_lds_kv, l_idx });
            try b.emit(&b.body, Op.Store, &.{ pl, c_f16_zero });
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_qm});
        try b.emit(&b.body, Op.Label, &.{lbl_qm});
        try b.emit(&b.body, Op.Branch, &.{lbl_q_cont});
    }
    try b.emit(&b.body, Op.Label, &.{lbl_q_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_q_pass, phi_q_pass, c_1 });
    try b.emit(&b.body, Op.Branch, &.{lbl_q_hdr});

    // Load Q_mat[0..15] (16 x 16x16 t_matA fragments) into wave registers
    try b.emit(&b.body, Op.Label, &.{lbl_q_exit});
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    var q_mats: [16]u32 = undefined;
    for (0..16) |k16| {
        const off_c = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, off_c, @intCast(k16 * 16) });
        const idx = if (k16 == 0) wave_lds_o_base else try b.iadd(t_u32, wave_lds_o_base, off_c);
        const pq = b.id();
        const qm = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pq, v_lds_kv, idx });
        try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matA, qm, pq, c_0, c_256 });
        q_mats[k16] = qm;
    }
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // Zero-initialize O_lds[wave][0..15][0..255] once before kb loop
    const lbl_oz_hdr = b.id();
    const lbl_oz_body = b.id();
    const lbl_oz_cont = b.id();
    const lbl_oz_exit = b.id();
    const phi_oz_r = b.id();
    const next_oz_r = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_oz_hdr});
    try b.emit(&b.body, Op.Label, &.{lbl_oz_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_oz_r, c_0, lbl_q_exit, next_oz_r, lbl_oz_cont });
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_oz_exit, lbl_oz_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_oz_r, c_16), lbl_oz_body, lbl_oz_exit });

    try b.emit(&b.body, Op.Label, &.{lbl_oz_body});
    {
        const o_base = try b.iadd(t_u32, wave_lds_o_base, try b.iadd(t_u32, try b.shl(t_u32, phi_oz_r, c_8), lane));
        for (0..8) |p| {
            const off_c = b.id();
            try b.emit(&b.types, Op.Constant, &.{ t_u32, off_c, @intCast(p * 32) });
            const o_idx = if (p == 0) o_base else try b.iadd(t_u32, o_base, off_c);
            const po = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, po, v_lds_o, o_idx });
            try b.emit(&b.body, Op.Store, &.{ po, c_f32_0 });
        }
        try b.emit(&b.body, Op.Branch, &.{lbl_oz_cont});
    }
    try b.emit(&b.body, Op.Label, &.{lbl_oz_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_oz_r, phi_oz_r, c_1 });
    try b.emit(&b.body, Op.Branch, &.{lbl_oz_hdr});
    try b.emit(&b.body, Op.Label, &.{lbl_oz_exit});

    // Helper: emit cooperative load of K or V [32, 256] tile into KV_lds
    const KvLoadCtx = struct {
        is_q8: bool,
        t_bool: u32,
        t_i32: u32,
        t_u32: u32,
        t_f16: u32,
        t_f32: u32,
        t_v2f16: u32,
        t_p_u32: u32,
        t_p_f16: u32,
        t_p_wg_f16: u32,
        c_0: u32,
        c_1: u32,
        c_2: u32,
        c_3: u32,
        c_4: u32,
        c_6: u32,
        c_7: u32,
        c_8: u32,
        c_16: u32,
        c_24: u32,
        c_32: u32,
        c_f16_zero: u32,
        v_lds_kv: u32,
        wave: u32,
        lane: u32,
        lane_div_8: u32,
        kvh: u32,
        max_len: u32,
        phi_kb: u32,

        fn emitTile(self_ctx: @This(), bb: *SpvBuilder, entry_lbl: u32, buf_p: u32, sc_buf_p: u32) !u32 {
            const lbl_hdr = bb.id();
            const lbl_body = bb.id();
            const lbl_cont = bb.id();
            const lbl_exit = bb.id();
            const phi_j = bb.id();
            const next_j = bb.id();

            try bb.emit(&bb.body, Op.Branch, &.{lbl_hdr});
            try bb.emit(&bb.body, Op.Label, &.{lbl_hdr});
            try bb.emit(&bb.body, Op.Phi, &.{ self_ctx.t_u32, phi_j, self_ctx.wave, entry_lbl, next_j, lbl_cont });
            try bb.emit(&bb.body, Op.LoopMerge, &.{ lbl_exit, lbl_cont, 0 });
            try bb.emit(&bb.body, Op.BranchConditional, &.{ try bb.ult(self_ctx.t_bool, phi_j, self_ctx.c_32), lbl_body, lbl_exit });

            try bb.emit(&bb.body, Op.Label, &.{lbl_body});
            {
                const ti = try bb.iadd(self_ctx.t_u32, self_ctx.phi_kb, phi_j);
                const t_ok = try bb.ult(self_ctx.t_bool, ti, self_ctx.max_len);
                const lds_j_base = try bb.shl(self_ctx.t_u32, phi_j, self_ctx.c_8);

                const lbl_t = bb.id();
                const lbl_e = bb.id();
                const lbl_m = bb.id();
                try bb.emit(&bb.body, Op.SelectionMerge, &.{ lbl_m, 0 });
                try bb.emit(&bb.body, Op.BranchConditional, &.{ t_ok, lbl_t, lbl_e });

                try bb.emit(&bb.body, Op.Label, &.{lbl_t});
                if (!self_ctx.is_q8) {
                    const g_base = try bb.iadd(self_ctx.t_u32, try bb.iadd(self_ctx.t_u32, try bb.shl(self_ctx.t_u32, ti, self_ctx.c_8), try bb.shl(self_ctx.t_u32, self_ctx.kvh, self_ctx.c_7)), self_ctx.lane);
                    const lds_f16_base = try bb.iadd(self_ctx.t_u32, lds_j_base, try bb.shl(self_ctx.t_u32, self_ctx.lane, self_ctx.c_1));
                    for (0..4) |c| {
                        const cu = bb.id();
                        const cl = bb.id();
                        try bb.emit(&bb.types, Op.Constant, &.{ self_ctx.t_u32, cu, @intCast(c * 32) });
                        try bb.emit(&bb.types, Op.Constant, &.{ self_ctx.t_u32, cl, @intCast(c * 64) });
                        const u_idx = if (c == 0) g_base else try bb.iadd(self_ctx.t_u32, g_base, cu);
                        const pu = bb.id();
                        const u_val = bb.id();
                        try bb.emit(&bb.body, Op.AccessChain, &.{ self_ctx.t_p_u32, pu, buf_p, self_ctx.c_0, u_idx });
                        try bb.emit(&bb.body, Op.Load, &.{ self_ctx.t_u32, u_val, pu, 2, 4 });
                        const v2 = try bb.bitcast(self_ctx.t_v2f16, u_val);
                        const h0 = bb.id();
                        const h1 = bb.id();
                        try bb.emit(&bb.body, Op.CompositeExtract, &.{ self_ctx.t_f16, h0, v2, 0 });
                        try bb.emit(&bb.body, Op.CompositeExtract, &.{ self_ctx.t_f16, h1, v2, 1 });
                        const d0 = if (c == 0) lds_f16_base else try bb.iadd(self_ctx.t_u32, lds_f16_base, cl);
                        const d1 = try bb.iadd(self_ctx.t_u32, d0, self_ctx.c_1);
                        const pd0 = bb.id();
                        const pd1 = bb.id();
                        try bb.emit(&bb.body, Op.AccessChain, &.{ self_ctx.t_p_wg_f16, pd0, self_ctx.v_lds_kv, d0 });
                        try bb.emit(&bb.body, Op.AccessChain, &.{ self_ctx.t_p_wg_f16, pd1, self_ctx.v_lds_kv, d1 });
                        try bb.emit(&bb.body, Op.Store, &.{ pd0, h0 });
                        try bb.emit(&bb.body, Op.Store, &.{ pd1, h1 });
                    }
                } else {
                    const g_base = try bb.iadd(self_ctx.t_u32, try bb.iadd(self_ctx.t_u32, try bb.shl(self_ctx.t_u32, ti, self_ctx.c_7), try bb.shl(self_ctx.t_u32, self_ctx.kvh, self_ctx.c_6)), self_ctx.lane);
                    const sc_base = try bb.iadd(self_ctx.t_u32, try bb.iadd(self_ctx.t_u32, try bb.shl(self_ctx.t_u32, ti, self_ctx.c_4), try bb.shl(self_ctx.t_u32, self_ctx.kvh, self_ctx.c_3)), self_ctx.lane_div_8);
                    const lds_f16_base = try bb.iadd(self_ctx.t_u32, lds_j_base, try bb.shl(self_ctx.t_u32, self_ctx.lane, self_ctx.c_2));
                    const bit_offs = [4]u32{ self_ctx.c_0, self_ctx.c_8, self_ctx.c_16, self_ctx.c_24 };
                    for (0..2) |c| {
                        const sc_idx = if (c == 0) sc_base else try bb.iadd(self_ctx.t_u32, sc_base, self_ctx.c_4);
                        const psc = bb.id();
                        const sc_h = bb.id();
                        try bb.emit(&bb.body, Op.AccessChain, &.{ self_ctx.t_p_f16, psc, sc_buf_p, self_ctx.c_0, sc_idx });
                        try bb.emit(&bb.body, Op.Load, &.{ self_ctx.t_f16, sc_h, psc, 2, 2 });
                        const sc_f32 = try bb.fconv(self_ctx.t_f32, sc_h);

                        const u_idx = if (c == 0) g_base else try bb.iadd(self_ctx.t_u32, g_base, self_ctx.c_32);
                        const pu = bb.id();
                        const u_val = bb.id();
                        try bb.emit(&bb.body, Op.AccessChain, &.{ self_ctx.t_p_u32, pu, buf_p, self_ctx.c_0, u_idx });
                        try bb.emit(&bb.body, Op.Load, &.{ self_ctx.t_u32, u_val, pu, 2, 4 });
                        const i_val = try bb.bitcast(self_ctx.t_i32, u_val);

                        for (0..4) |bi| {
                            const ext_i = try bb.bfsextract(self_ctx.t_i32, i_val, bit_offs[bi], self_ctx.c_8);
                            const f_val = try bb.s2f(self_ctx.t_f32, ext_i);
                            const h_val = try bb.fconv(self_ctx.t_f16, try bb.fmul(self_ctx.t_f32, f_val, sc_f32));
                            const d_off = bb.id();
                            try bb.emit(&bb.types, Op.Constant, &.{ self_ctx.t_u32, d_off, @intCast(c * 128 + bi) });
                            const d_idx = if (c == 0 and bi == 0) lds_f16_base else try bb.iadd(self_ctx.t_u32, lds_f16_base, d_off);
                            const pd = bb.id();
                            try bb.emit(&bb.body, Op.AccessChain, &.{ self_ctx.t_p_wg_f16, pd, self_ctx.v_lds_kv, d_idx });
                            try bb.emit(&bb.body, Op.Store, &.{ pd, h_val });
                        }
                    }
                }
                try bb.emit(&bb.body, Op.Branch, &.{lbl_m});

                try bb.emit(&bb.body, Op.Label, &.{lbl_e});
                {
                    const lds_pad_base = try bb.iadd(self_ctx.t_u32, lds_j_base, self_ctx.lane);
                    for (0..8) |k| {
                        const off_c = bb.id();
                        try bb.emit(&bb.types, Op.Constant, &.{ self_ctx.t_u32, off_c, @intCast(k * 32) });
                        const l_idx = if (k == 0) lds_pad_base else try bb.iadd(self_ctx.t_u32, lds_pad_base, off_c);
                        const pd = bb.id();
                        try bb.emit(&bb.body, Op.AccessChain, &.{ self_ctx.t_p_wg_f16, pd, self_ctx.v_lds_kv, l_idx });
                        try bb.emit(&bb.body, Op.Store, &.{ pd, self_ctx.c_f16_zero });
                    }
                }
                try bb.emit(&bb.body, Op.Branch, &.{lbl_m});
                try bb.emit(&bb.body, Op.Label, &.{lbl_m});
                try bb.emit(&bb.body, Op.Branch, &.{lbl_cont});
            }
            try bb.emit(&bb.body, Op.Label, &.{lbl_cont});
            try bb.emit(&bb.body, Op.IAdd, &.{ self_ctx.t_u32, next_j, phi_j, self_ctx.c_2 });
            try bb.emit(&bb.body, Op.Branch, &.{lbl_hdr});

            try bb.emit(&bb.body, Op.Label, &.{lbl_exit});
            return lbl_exit;
        }
    };

    // =========================================================================
    // Main KV-block loop: kb = 0 .. max_len step 32
    // =========================================================================
    const lbl_kb_hdr = b.id();
    const lbl_kb_body = b.id();
    const lbl_kb_cont = b.id();
    const lbl_kb_exit = b.id();
    const phi_kb = b.id();
    const phi_m = b.id();
    const phi_l = b.id();
    const next_kb = b.id();
    const m_after_sm = b.id();
    const l_after_sm = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_kb_hdr});
    try b.emit(&b.body, Op.Label, &.{lbl_kb_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_kb, c_0, lbl_oz_exit, next_kb, lbl_kb_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_f32, phi_m, c_f32_ninf, lbl_oz_exit, m_after_sm, lbl_kb_cont });
    try b.emit(&b.body, Op.Phi, &.{ t_f32, phi_l, c_f32_0, lbl_oz_exit, l_after_sm, lbl_kb_cont });
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_kb_exit, lbl_kb_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_kb, max_len), lbl_kb_body, lbl_kb_exit });

    try b.emit(&b.body, Op.Label, &.{lbl_kb_body});

    const kv_ctx = KvLoadCtx{
        .is_q8 = is_q8,
        .t_bool = t_bool,
        .t_i32 = t_i32,
        .t_u32 = t_u32,
        .t_f16 = t_f16,
        .t_f32 = t_f32,
        .t_v2f16 = t_v2f16,
        .t_p_u32 = t_p_u32,
        .t_p_f16 = t_p_f16,
        .t_p_wg_f16 = t_p_wg_f16,
        .c_0 = c_0,
        .c_1 = c_1,
        .c_2 = c_2,
        .c_3 = c_3,
        .c_4 = c_4,
        .c_6 = c_6,
        .c_7 = c_7,
        .c_8 = c_8,
        .c_16 = c_16,
        .c_24 = c_24,
        .c_32 = c_32,
        .c_f16_zero = c_f16_zero,
        .v_lds_kv = v_lds_kv,
        .wave = wave,
        .lane = lane,
        .lane_div_8 = lane_div_8,
        .kvh = kvh,
        .max_len = max_len,
        .phi_kb = phi_kb,
    };

    // --- Step 1: Load K[32, 256] -> KV_lds ---
    const lbl_k_exit = try kv_ctx.emitTile(&b, lbl_kb_body, p_kk_buf, p_kk_sc_buf);
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // --- Step 2: S[16, 32] = Q_mat @ K^T via 16x16x16 WMMA -> S_lds[wave] ---
    var s0 = c_matC_zero;
    var s1 = c_matC_zero;
    for (0..16) |k16| {
        const idx0_c = b.id();
        const idx1_c = b.id();
        try b.emit(&b.types, Op.Constant, &.{ t_u32, idx0_c, @intCast(k16 * 16) });
        try b.emit(&b.types, Op.Constant, &.{ t_u32, idx1_c, @intCast(4096 + k16 * 16) });
        const pk0 = b.id();
        const pk1 = b.id();
        const mk0 = b.id();
        const mk1 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pk0, v_lds_kv, idx0_c });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pk1, v_lds_kv, idx1_c });
        try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matB, mk0, pk0, c_1, c_256 });
        try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matB, mk1, pk1, c_1, c_256 });
        const ns0 = b.id();
        const ns1 = b.id();
        try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, ns0, q_mats[k16], mk0, s0 });
        try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, ns1, q_mats[k16], mk1, s1 });
        s0 = ns0;
        s1 = ns1;
    }
    const ps0 = b.id();
    const ps1 = b.id();
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, ps0, v_lds_s, wave_lds_s_base });
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, ps1, v_lds_s, try b.iadd(t_u32, wave_lds_s_base, c_16) });
    try b.emit(&b.body, Op.CooperativeMatrixStoreKHR, &.{ ps0, s0, c_0, c_32 });
    try b.emit(&b.body, Op.CooperativeMatrixStoreKHR, &.{ ps1, s1, c_0, c_32 });
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // --- Step 3a: Load V[32, 256] -> KV_lds ---
    const lbl_v_exit = try kv_ctx.emitTile(&b, lbl_k_exit, p_kv_buf, p_kv_sc_buf);

    // --- Step 3b: Causal online softmax on S_lds[wave] (lane < 16) -> P_lds[wave], S_lds[wave][r][0] = alpha ---
    const lbl_sm_then = b.id();
    const lbl_sm_merge = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_sm_merge, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ lane_lt_16, lbl_sm_then, lbl_sm_merge });

    var m_l16: u32 = 0;
    var l_l16: u32 = 0;
    var lbl_sm_then_merge: u32 = 0;
    try b.emit(&b.body, Op.Label, &.{lbl_sm_then});
    {
        // Pass 1: find tile_max over j = 0..31 with causal mask
        const lbl_sm1_hdr = b.id();
        const lbl_sm1_body = b.id();
        const lbl_sm1_cont = b.id();
        const lbl_sm1_exit = b.id();
        const phi_j1 = b.id();
        const phi_tmax = b.id();
        const next_j1 = b.id();
        const next_tmax = b.id();

        try b.emit(&b.body, Op.Branch, &.{lbl_sm1_hdr});
        try b.emit(&b.body, Op.Label, &.{lbl_sm1_hdr});
        try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_j1, c_0, lbl_sm_then, next_j1, lbl_sm1_cont });
        try b.emit(&b.body, Op.Phi, &.{ t_f32, phi_tmax, c_f32_ninf, lbl_sm_then, next_tmax, lbl_sm1_cont });
        try b.emit(&b.body, Op.LoopMerge, &.{ lbl_sm1_exit, lbl_sm1_cont, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_j1, c_32), lbl_sm1_body, lbl_sm1_exit });

        try b.emit(&b.body, Op.Label, &.{lbl_sm1_body});
        {
            const k_pos = try b.iadd(t_u32, phi_kb, phi_j1);
            const valid = try b.land(t_bool, my_row_ok, try b.ule(t_bool, k_pos, my_last_key));
            const ps = b.id();
            const s_raw = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, ps, v_lds_s, try b.iadd(t_u32, my_s_row_base, phi_j1) });
            try b.emit(&b.body, Op.Load, &.{ t_f32, s_raw, ps });
            const s_j = try b.select(t_f32, valid, s_raw, c_f32_ninf);
            try b.emit(&b.body, Op.ExtInst, &.{ t_f32, next_tmax, glsl_ext, GLSL.FMax, phi_tmax, s_j });
            try b.emit(&b.body, Op.Branch, &.{lbl_sm1_cont});
        }
        try b.emit(&b.body, Op.Label, &.{lbl_sm1_cont});
        try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_j1, phi_j1, c_1 });
        try b.emit(&b.body, Op.Branch, &.{lbl_sm1_hdr});

        try b.emit(&b.body, Op.Label, &.{lbl_sm1_exit});
        const m_new = try b.ext2(t_f32, glsl_ext, GLSL.FMax, phi_m, phi_tmax);
        const m_active = try b.fgt(t_bool, m_new, c_f32_neg1e30);

        const lbl_sm_act = b.id();
        const lbl_sm_inact = b.id();
        lbl_sm_then_merge = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_sm_then_merge, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ m_active, lbl_sm_act, lbl_sm_inact });

        // Active branch (m_new > -1e30)
        var alpha_on: u32 = 0;
        var phi_l2: u32 = 0;
        var lbl_sm2_exit: u32 = 0;
        try b.emit(&b.body, Op.Label, &.{lbl_sm_act});
        {
            const m_prev_ok = try b.fgt(t_bool, phi_m, c_f32_neg1e30);
            const lbl_alpha_t = b.id();
            const lbl_alpha_m = b.id();
            try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_alpha_m, 0 });
            try b.emit(&b.body, Op.BranchConditional, &.{ m_prev_ok, lbl_alpha_t, lbl_alpha_m });

            try b.emit(&b.body, Op.Label, &.{lbl_alpha_t});
            const alpha_exp = try b.ext1(t_f32, glsl_ext, GLSL.Exp2, try b.fsub(t_f32, phi_m, m_new));
            try b.emit(&b.body, Op.Branch, &.{lbl_alpha_m});

            try b.emit(&b.body, Op.Label, &.{lbl_alpha_m});
            alpha_on = b.id();
            try b.emit(&b.body, Op.Phi, &.{ t_f32, alpha_on, alpha_exp, lbl_alpha_t, c_f32_0, lbl_sm_act });
            const l_init = try b.fmul(t_f32, phi_l, alpha_on);

            // Pass 2: exp2(s_j - m_new) -> P_lds, accumulate l
            const lbl_sm2_hdr = b.id();
            const lbl_sm2_body = b.id();
            const lbl_sm2_cont = b.id();
            lbl_sm2_exit = b.id();
            const phi_j2 = b.id();
            phi_l2 = b.id();
            const next_j2 = b.id();
            const next_l2 = b.id();

            try b.emit(&b.body, Op.Branch, &.{lbl_sm2_hdr});
            try b.emit(&b.body, Op.Label, &.{lbl_sm2_hdr});
            try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_j2, c_0, lbl_alpha_m, next_j2, lbl_sm2_cont });
            try b.emit(&b.body, Op.Phi, &.{ t_f32, phi_l2, l_init, lbl_alpha_m, next_l2, lbl_sm2_cont });
            try b.emit(&b.body, Op.LoopMerge, &.{ lbl_sm2_exit, lbl_sm2_cont, 0 });
            try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_j2, c_32), lbl_sm2_body, lbl_sm2_exit });

            try b.emit(&b.body, Op.Label, &.{lbl_sm2_body});
            {
                const k_pos2 = try b.iadd(t_u32, phi_kb, phi_j2);
                const ps2 = b.id();
                const s_raw2 = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, ps2, v_lds_s, try b.iadd(t_u32, my_s_row_base, phi_j2) });
                try b.emit(&b.body, Op.Load, &.{ t_f32, s_raw2, ps2 });
                const p_ok = try b.land(t_bool, try b.land(t_bool, my_row_ok, try b.ule(t_bool, k_pos2, my_last_key)), try b.fgt(t_bool, s_raw2, c_f32_neg1e30));
                const s_safe = try b.select(t_f32, p_ok, try b.fsub(t_f32, s_raw2, m_new), c_f32_neg1000);
                const p_exp = try b.ext1(t_f32, glsl_ext, GLSL.Exp2, s_safe);
                const p_val = try b.select(t_f32, p_ok, p_exp, c_f32_0);
                try b.emit(&b.body, Op.FAdd, &.{ t_f32, next_l2, phi_l2, p_val });
                const p16 = try b.fconv(t_f16, p_val);
                const pp = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pp, v_lds_p, try b.iadd(t_u32, my_s_row_base, phi_j2) });
                try b.emit(&b.body, Op.Store, &.{ pp, p16 });
                try b.emit(&b.body, Op.Branch, &.{lbl_sm2_cont});
            }
            try b.emit(&b.body, Op.Label, &.{lbl_sm2_cont});
            try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_j2, phi_j2, c_1 });
            try b.emit(&b.body, Op.Branch, &.{lbl_sm2_hdr});

            try b.emit(&b.body, Op.Label, &.{lbl_sm2_exit});
            try b.emit(&b.body, Op.Branch, &.{lbl_sm_then_merge});
        }

        // Inactive branch (m_new == -inf -> zero P_lds, alpha = 0.0)
        var lbl_smz_exit: u32 = 0;
        try b.emit(&b.body, Op.Label, &.{lbl_sm_inact});
        {
            const lbl_smz_hdr = b.id();
            const lbl_smz_body = b.id();
            const lbl_smz_cont = b.id();
            lbl_smz_exit = b.id();
            const phi_jz = b.id();
            const next_jz = b.id();

            try b.emit(&b.body, Op.Branch, &.{lbl_smz_hdr});
            try b.emit(&b.body, Op.Label, &.{lbl_smz_hdr});
            try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_jz, c_0, lbl_sm_inact, next_jz, lbl_smz_cont });
            try b.emit(&b.body, Op.LoopMerge, &.{ lbl_smz_exit, lbl_smz_cont, 0 });
            try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_jz, c_32), lbl_smz_body, lbl_smz_exit });

            try b.emit(&b.body, Op.Label, &.{lbl_smz_body});
            const pp = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pp, v_lds_p, try b.iadd(t_u32, my_s_row_base, phi_jz) });
            try b.emit(&b.body, Op.Store, &.{ pp, c_f16_zero });
            try b.emit(&b.body, Op.Branch, &.{lbl_smz_cont});

            try b.emit(&b.body, Op.Label, &.{lbl_smz_cont});
            try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_jz, phi_jz, c_1 });
            try b.emit(&b.body, Op.Branch, &.{lbl_smz_hdr});

            try b.emit(&b.body, Op.Label, &.{lbl_smz_exit});
            try b.emit(&b.body, Op.Branch, &.{lbl_sm_then_merge});
        }

        try b.emit(&b.body, Op.Label, &.{lbl_sm_then_merge});
        m_l16 = b.id();
        l_l16 = b.id();
        const alpha_l16 = b.id();
        try b.emit(&b.body, Op.Phi, &.{ t_f32, m_l16, m_new, lbl_sm2_exit, phi_m, lbl_smz_exit });
        try b.emit(&b.body, Op.Phi, &.{ t_f32, l_l16, phi_l2, lbl_sm2_exit, phi_l, lbl_smz_exit });
        try b.emit(&b.body, Op.Phi, &.{ t_f32, alpha_l16, alpha_on, lbl_sm2_exit, c_f32_0, lbl_smz_exit });
        const pa = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, pa, v_lds_s, my_s_row_base });
        try b.emit(&b.body, Op.Store, &.{ pa, alpha_l16 });
        try b.emit(&b.body, Op.Branch, &.{lbl_sm_merge});
    }

    try b.emit(&b.body, Op.Label, &.{lbl_sm_merge});
    try b.emit(&b.body, Op.Phi, &.{ t_f32, m_after_sm, m_l16, lbl_sm_then_merge, phi_m, lbl_v_exit });
    try b.emit(&b.body, Op.Phi, &.{ t_f32, l_after_sm, l_l16, lbl_sm_then_merge, phi_l, lbl_v_exit });

    // WG barrier: makes V in KV_lds, P in P_lds, and alpha in S_lds[wave][r][0] visible!
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });

    // --- Step 3c: Rescale O_lds[wave] by alpha (only for phi_kb > 0) ---
    const need_rescale = try b.ult(t_bool, c_0, phi_kb);
    const lbl_rs_t = b.id();
    const lbl_rs_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_rs_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ need_rescale, lbl_rs_t, lbl_rs_m });

    try b.emit(&b.body, Op.Label, &.{lbl_rs_t});
    {
        const lbl_rs_hdr = b.id();
        const lbl_rs_body = b.id();
        const lbl_rs_cont = b.id();
        const lbl_rs_exit = b.id();
        const phi_rs_r = b.id();
        const next_rs_r = b.id();

        try b.emit(&b.body, Op.Branch, &.{lbl_rs_hdr});
        try b.emit(&b.body, Op.Label, &.{lbl_rs_hdr});
        try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_rs_r, c_0, lbl_rs_t, next_rs_r, lbl_rs_cont });
        try b.emit(&b.body, Op.LoopMerge, &.{ lbl_rs_exit, lbl_rs_cont, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_rs_r, c_16), lbl_rs_body, lbl_rs_exit });

        try b.emit(&b.body, Op.Label, &.{lbl_rs_body});
        {
            const pa = b.id();
            const alpha_r = b.id();
            const a_idx = try b.iadd(t_u32, wave_lds_s_base, try b.shl(t_u32, phi_rs_r, c_5));
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, pa, v_lds_s, a_idx });
            try b.emit(&b.body, Op.Load, &.{ t_f32, alpha_r, pa });

            // Skip O_lds rescale for this row when alpha_r == 1.0 (uniform across wave)
            const need_row_rs = try b.fgt(t_bool, c_f32_1, alpha_r);
            const lbl_rr_t = b.id();
            const lbl_rr_m = b.id();
            try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_rr_m, 0 });
            try b.emit(&b.body, Op.BranchConditional, &.{ need_row_rs, lbl_rr_t, lbl_rr_m });

            try b.emit(&b.body, Op.Label, &.{lbl_rr_t});
            {
                const o_base = try b.iadd(t_u32, wave_lds_o_base, try b.iadd(t_u32, try b.shl(t_u32, phi_rs_r, c_8), lane));
                for (0..8) |p| {
                    const off_c = b.id();
                    try b.emit(&b.types, Op.Constant, &.{ t_u32, off_c, @intCast(p * 32) });
                    const o_idx = if (p == 0) o_base else try b.iadd(t_u32, o_base, off_c);
                    const po = b.id();
                    const ov = b.id();
                    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, po, v_lds_o, o_idx });
                    try b.emit(&b.body, Op.Load, &.{ t_f32, ov, po });
                    const scaled = try b.fmul(t_f32, ov, alpha_r);
                    try b.emit(&b.body, Op.Store, &.{ po, scaled });
                }
                try b.emit(&b.body, Op.Branch, &.{lbl_rr_m});
            }
            try b.emit(&b.body, Op.Label, &.{lbl_rr_m});
            try b.emit(&b.body, Op.Branch, &.{lbl_rs_cont});
        }
        try b.emit(&b.body, Op.Label, &.{lbl_rs_cont});
        try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_rs_r, phi_rs_r, c_1 });
        try b.emit(&b.body, Op.Branch, &.{lbl_rs_hdr});

        try b.emit(&b.body, Op.Label, &.{lbl_rs_exit});
        try b.emit(&b.body, Op.ControlBarrier, &.{ c_3, c_3, c_barrier_sem });
        try b.emit(&b.body, Op.Branch, &.{lbl_rs_m});
    }
    try b.emit(&b.body, Op.Label, &.{lbl_rs_m});

    // --- Step 4: O_tile[16, 256] = P @ V via WMMA (8 pairs of 16x16 tiles staged in S_lds[wave]) ---
    const pp0 = b.id();
    const pp1 = b.id();
    const mat_p0 = b.id();
    const mat_p1 = b.id();
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pp0, v_lds_p, wave_lds_s_base });
    try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pp1, v_lds_p, try b.iadd(t_u32, wave_lds_s_base, c_16) });
    try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matA, mat_p0, pp0, c_0, c_32 });
    try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matA, mat_p1, pp1, c_0, c_32 });

    const lbl_pv_hdr = b.id();
    const lbl_pv_body = b.id();
    const lbl_pv_cont = b.id();
    const lbl_pv_exit = b.id();
    const phi_p = b.id();
    const next_p = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_pv_hdr});
    try b.emit(&b.body, Op.Label, &.{lbl_pv_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_p, c_0, lbl_rs_m, next_p, lbl_pv_cont });
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_pv_exit, lbl_pv_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_p, c_8), lbl_pv_body, lbl_pv_exit });

    try b.emit(&b.body, Op.Label, &.{lbl_pv_body});
    {
        const d0 = try b.shl(t_u32, phi_p, c_5); // p * 32
        const d1 = try b.iadd(t_u32, d0, c_16);
        const pv00 = b.id();
        const pv01 = b.id();
        const pv10 = b.id();
        const pv11 = b.id();
        const mv00 = b.id();
        const mv01 = b.id();
        const mv10 = b.id();
        const mv11 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pv00, v_lds_kv, d0 });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pv01, v_lds_kv, d1 });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pv10, v_lds_kv, try b.iadd(t_u32, c_4096, d0) });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f16, pv11, v_lds_kv, try b.iadd(t_u32, c_4096, d1) });
        try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matB, mv00, pv00, c_0, c_256 });
        try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matB, mv01, pv01, c_0, c_256 });
        try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matB, mv10, pv10, c_0, c_256 });
        try b.emit(&b.body, Op.CooperativeMatrixLoadKHR, &.{ t_matB, mv11, pv11, c_0, c_256 });

        const o0_t = b.id();
        const o0 = b.id();
        const o1_t = b.id();
        const o1 = b.id();
        try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, o0_t, mat_p0, mv00, c_matC_zero });
        try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, o0, mat_p1, mv10, o0_t });
        try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, o1_t, mat_p0, mv01, c_matC_zero });
        try b.emit(&b.body, Op.CooperativeMatrixMulAddKHR, &.{ t_matC, o1, mat_p1, mv11, o1_t });

        const pso0 = b.id();
        const pso1 = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, pso0, v_lds_s, wave_lds_s_base });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, pso1, v_lds_s, try b.iadd(t_u32, wave_lds_s_base, c_16) });
        try b.emit(&b.body, Op.CooperativeMatrixStoreKHR, &.{ pso0, o0, c_0, c_32 });
        try b.emit(&b.body, Op.CooperativeMatrixStoreKHR, &.{ pso1, o1, c_0, c_32 });
        try b.emit(&b.body, Op.ControlBarrier, &.{ c_3, c_3, c_barrier_sem });

        // Accumulate S_lds[wave][r][lane] into O_lds[wave][r][d0 + lane]
        const lbl_ac_hdr = b.id();
        const lbl_ac_body = b.id();
        const lbl_ac_cont = b.id();
        const lbl_ac_exit = b.id();
        const phi_ar = b.id();
        const next_ar = b.id();

        try b.emit(&b.body, Op.Branch, &.{lbl_ac_hdr});
        try b.emit(&b.body, Op.Label, &.{lbl_ac_hdr});
        try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_ar, c_0, lbl_pv_body, next_ar, lbl_ac_cont });
        try b.emit(&b.body, Op.LoopMerge, &.{ lbl_ac_exit, lbl_ac_cont, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_ar, c_16), lbl_ac_body, lbl_ac_exit });

        try b.emit(&b.body, Op.Label, &.{lbl_ac_body});
        {
            const s_idx = try b.iadd(t_u32, wave_lds_s_base, try b.iadd(t_u32, try b.shl(t_u32, phi_ar, c_5), lane));
            const ps_r = b.id();
            const s_val = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, ps_r, v_lds_s, s_idx });
            try b.emit(&b.body, Op.Load, &.{ t_f32, s_val, ps_r });

            const o_idx = try b.iadd(t_u32, wave_lds_o_base, try b.iadd(t_u32, try b.shl(t_u32, phi_ar, c_8), try b.iadd(t_u32, d0, lane)));
            const po = b.id();
            const o_cur = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, po, v_lds_o, o_idx });
            try b.emit(&b.body, Op.Load, &.{ t_f32, o_cur, po });
            try b.emit(&b.body, Op.Store, &.{ po, try b.fadd(t_f32, o_cur, s_val) });
            try b.emit(&b.body, Op.Branch, &.{lbl_ac_cont});
        }
        try b.emit(&b.body, Op.Label, &.{lbl_ac_cont});
        try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_ar, phi_ar, c_1 });
        try b.emit(&b.body, Op.Branch, &.{lbl_ac_hdr});

        try b.emit(&b.body, Op.Label, &.{lbl_ac_exit});
        try b.emit(&b.body, Op.ControlBarrier, &.{ c_3, c_3, c_barrier_sem });
        try b.emit(&b.body, Op.Branch, &.{lbl_pv_cont});
    }
    try b.emit(&b.body, Op.Label, &.{lbl_pv_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_p, phi_p, c_1 });
    try b.emit(&b.body, Op.Branch, &.{lbl_pv_hdr});

    try b.emit(&b.body, Op.Label, &.{lbl_pv_exit});
    // WG barrier before next kb iteration overwrites KV_lds
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_2, c_2, c_barrier_sem });
    try b.emit(&b.body, Op.Branch, &.{lbl_kb_cont});

    try b.emit(&b.body, Op.Label, &.{lbl_kb_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_kb, phi_kb, c_32 });
    try b.emit(&b.body, Op.Branch, &.{lbl_kb_hdr});

    // =========================================================================
    // Epilogue: normalize by 1/l, multiply by sigmoid(gate), write mo_addr for t < n
    // =========================================================================
    try b.emit(&b.body, Op.Label, &.{lbl_kb_exit});
    const lbl_il_m = b.id();
    {
        const lbl_il_t = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_il_m, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ lane_lt_16, lbl_il_t, lbl_il_m });

        try b.emit(&b.body, Op.Label, &.{lbl_il_t});
        {
            const l_pos = try b.fgt(t_bool, phi_l, c_f32_0);
            const lbl_dv_t = b.id();
            const lbl_dv_m = b.id();
            try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_dv_m, 0 });
            try b.emit(&b.body, Op.BranchConditional, &.{ l_pos, lbl_dv_t, lbl_dv_m });

            try b.emit(&b.body, Op.Label, &.{lbl_dv_t});
            const inv_v = try b.fdiv(t_f32, c_f32_1, phi_l);
            try b.emit(&b.body, Op.Branch, &.{lbl_dv_m});

            try b.emit(&b.body, Op.Label, &.{lbl_dv_m});
            const inv_l = b.id();
            try b.emit(&b.body, Op.Phi, &.{ t_f32, inv_l, inv_v, lbl_dv_t, c_f32_0, lbl_il_t });
            const pi = b.id();
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, pi, v_lds_s, my_s_row_base });
            try b.emit(&b.body, Op.Store, &.{ pi, inv_l });
            try b.emit(&b.body, Op.Branch, &.{lbl_il_m});
        }
        try b.emit(&b.body, Op.Label, &.{lbl_il_m});
    }
    try b.emit(&b.body, Op.ControlBarrier, &.{ c_3, c_3, c_barrier_sem });

    const lbl_ep_hdr = b.id();
    const lbl_ep_body = b.id();
    const lbl_ep_cont = b.id();
    const lbl_ep_exit = b.id();
    const phi_er = b.id();
    const next_er = b.id();

    try b.emit(&b.body, Op.Branch, &.{lbl_ep_hdr});
    try b.emit(&b.body, Op.Label, &.{lbl_ep_hdr});
    try b.emit(&b.body, Op.Phi, &.{ t_u32, phi_er, c_0, lbl_il_m, next_er, lbl_ep_cont });
    try b.emit(&b.body, Op.LoopMerge, &.{ lbl_ep_exit, lbl_ep_cont, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ try b.ult(t_bool, phi_er, c_16), lbl_ep_body, lbl_ep_exit });

    try b.emit(&b.body, Op.Label, &.{lbl_ep_body});
    {
        const row = try b.iadd(t_u32, try b.shl(t_u32, wave, c_4), phi_er);
        const qi = try b.shr(t_u32, row, c_3);
        const hg = try b.band(t_u32, row, c_7);
        const t_r = try b.iadd(t_u32, t0_wg, qi);
        const h_r = try b.iadd(t_u32, kvh_x8, hg);
        const r_ok = try b.ult(t_bool, t_r, n_val);

        const lbl_wt = b.id();
        const lbl_wm = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_wm, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ r_ok, lbl_wt, lbl_wm });

        try b.emit(&b.body, Op.Label, &.{lbl_wt});
        {
            const pi = b.id();
            const inv_l_r = b.id();
            const il_idx = try b.iadd(t_u32, wave_lds_s_base, try b.shl(t_u32, phi_er, c_5));
            try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, pi, v_lds_s, il_idx });
            try b.emit(&b.body, Op.Load, &.{ t_f32, inv_l_r, pi });

            const o_base = try b.iadd(t_u32, wave_lds_o_base, try b.iadd(t_u32, try b.shl(t_u32, phi_er, c_8), lane));
            const g_base = try b.iadd(t_u32, try b.iadd(t_u32, try b.shl(t_u32, t_r, c_12), try b.shl(t_u32, h_r, c_8)), lane);

            for (0..8) |p| {
                const off_c = b.id();
                try b.emit(&b.types, Op.Constant, &.{ t_u32, off_c, @intCast(p * 32) });
                const o_idx = if (p == 0) o_base else try b.iadd(t_u32, o_base, off_c);
                const g_idx = if (p == 0) g_base else try b.iadd(t_u32, g_base, off_c);

                const po = b.id();
                const ov = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_wg_f32, po, v_lds_o, o_idx });
                try b.emit(&b.body, Op.Load, &.{ t_f32, ov, po });

                const pg = b.id();
                const gv = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pg, p_g_buf, c_0, g_idx });
                try b.emit(&b.body, Op.Load, &.{ t_f32, gv, pg, 2, 4 });

                const exp_ng = try b.ext1(t_f32, glsl_ext, GLSL.Exp, try b.fneg(t_f32, gv));
                const sig = try b.fdiv(t_f32, c_f32_1, try b.fadd(t_f32, c_f32_1, exp_ng));
                const out_v = try b.fmul(t_f32, try b.fmul(t_f32, ov, inv_l_r), sig);

                const pm = b.id();
                try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pm, p_mo_buf, c_0, g_idx });
                try b.emit(&b.body, Op.Store, &.{ pm, out_v, 2, 4 });
            }
            try b.emit(&b.body, Op.Branch, &.{lbl_wm});
        }
        try b.emit(&b.body, Op.Label, &.{lbl_wm});
        try b.emit(&b.body, Op.Branch, &.{lbl_ep_cont});
    }
    try b.emit(&b.body, Op.Label, &.{lbl_ep_cont});
    try b.emit(&b.body, Op.IAdd, &.{ t_u32, next_er, phi_er, c_1 });
    try b.emit(&b.body, Op.Branch, &.{lbl_ep_hdr});

    try b.emit(&b.body, Op.Label, &.{lbl_ep_exit});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

test "vk_spv emits valid SPIR-V 1.6 WMMA and MoE binaries" {
    const a = std.testing.allocator;
    const bins = [_][]u32{
        try emitWmmaGemm(a, .iron_int4),
        try emitWmmaGemm(a, .q8_planar),
        try emitMoeWmma(a, false),
        try emitMoeWmma(a, true),
        try emitMoeSwigluF16(a),
        try emitMoeReduceAdd(a),
        try emitHcSiluF16(a),
        try emitHcOutMix(a),
        try emitFlashAttnPrefill(a, 0),
        try emitFlashAttnPrefill(a, 1),
    };
    defer for (bins) |spv| a.free(spv);
    for (bins) |spv| {
        try std.testing.expect(spv.len > 40);
        try std.testing.expectEqual(SPV_MAGIC, spv[0]);
        try std.testing.expectEqual(SPV_VERSION_1_6, spv[1]);
        const bound = spv[3];
        try std.testing.expect(bound > 10);
        var i: usize = 5;
        while (i < spv.len) {
            const wc: usize = spv[i] >> 16;
            try std.testing.expect(wc >= 1);
            try std.testing.expect(i + wc <= spv.len);
            i += wc;
        }
        try std.testing.expectEqual(spv.len, i);
    }
    try std.testing.expectError(error.UnsupportedKvMode, emitFlashAttnPrefill(a, 2));
}

test "vk_spv emitFlashAttnPrefill F16 and Q8_32 structural validation" {
    const a = std.testing.allocator;
    for ([_]u32{ 0, 1 }) |kv_mode| {
        const spv = try emitFlashAttnPrefill(a, kv_mode);
        defer a.free(spv);
        try std.testing.expectEqual(SPV_MAGIC, spv[0]);
        try std.testing.expectEqual(SPV_VERSION_1_6, spv[1]);
        const bound = spv[3];
        try std.testing.expect(bound > 100);

        var has_coop_mul = false;
        var has_local_size_64 = false;
        var i: usize = 5;
        while (i < spv.len) {
            const wc: usize = spv[i] >> 16;
            const opcode: u16 = @intCast(spv[i] & 0xFFFF);
            try std.testing.expect(wc >= 1);
            try std.testing.expect(i + wc <= spv.len);

            if (opcode == Op.CooperativeMatrixMulAddKHR) {
                has_coop_mul = true;
                try std.testing.expect(spv[i + 2] < bound);
            } else if (opcode == Op.ExecutionMode and wc >= 6 and spv[i + 2] == 17) {
                has_local_size_64 = (spv[i + 3] == 64 and spv[i + 4] == 1 and spv[i + 5] == 1);
            }
            i += wc;
        }
        try std.testing.expectEqual(spv.len, i);
        try std.testing.expect(has_coop_mul);
        try std.testing.expect(has_local_size_64);
    }
}

/// Emit GPU 2D SnakeBeta in-place on NHWC f32: x[i] += inv_beta[f] * sin(x[i] * alpha[f])^2
pub fn emitSnakeBetaF32(allocator: std.mem.Allocator) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    const glsl_ext = b.id();
    try b.emitStr(&b.ext_inst, Op.ExtInstImport, &.{glsl_ext}, "GLSL.std.450", &.{});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_0, 0 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_1, 1 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_2, 2 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_3, 3 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_4, 4 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_5, 5 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 0, Dec.Offset, 0 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 1, Dec.Offset, 8 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 2, Dec.Offset, 16 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 3, Dec.Offset, 24 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 4, Dec.Offset, 28 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 5, Dec.Offset, 32 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 6, Dec.Offset, 36 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const v_gid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_gid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_gid, Dec.BuiltIn, BI.GlobalInvocationId });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_gid, v_pc });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 256, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    try b.emit(&b.body, Op.Label, &.{b.id()});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const x_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const a_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const ib_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_2);
    const total_elems = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const W = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_4);
    const C = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_5);

    const gid_v = b.id();
    const gx = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, gid_v, v_gid });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, gx, gid_v, 0 });

    const ok = try b.ult(t_bool, gx, total_elems);
    const lbl_t = b.id();
    const lbl_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ ok, lbl_t, lbl_m });
    try b.emit(&b.body, Op.Label, &.{lbl_t});
    {
        const p_x = b.id();
        const p_a = b.id();
        const p_ib = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_x, x_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_a, a_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_ib, ib_addr });

        const tf = try b.udiv(t_u32, gx, C);
        const f = try b.umod(t_u32, tf, W);

        const px = b.id();
        const pa = b.id();
        const pib = b.id();
        const vx = b.id();
        const va = b.id();
        const vib = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, px, p_x, c_0, gx });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pa, p_a, c_0, f });
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, pib, p_ib, c_0, f });
        try b.emit(&b.body, Op.Load, &.{ t_f32, vx, px, 2, 4 });
        try b.emit(&b.body, Op.Load, &.{ t_f32, va, pa, 2, 4 });
        try b.emit(&b.body, Op.Load, &.{ t_f32, vib, pib, 2, 4 });

        const arg = try b.fmul(t_f32, vx, va);
        const s = b.id();
        try b.emit(&b.body, Op.ExtInst, &.{ t_f32, s, glsl_ext, 13, arg }); // Sin = 13
        const s2 = try b.fmul(t_f32, s, s);
        const delta = try b.fmul(t_f32, s2, vib);
        const res = try b.fadd(t_f32, vx, delta);
        try b.emit(&b.body, Op.Store, &.{ px, res, 2, 4 });
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_m});
    try b.emit(&b.body, Op.Label, &.{lbl_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit GPU 3x3 pad=1 im2col (f32 NHWC -> f16 [cur_h*W, 9*C])
pub fn emitIm2Col3x3F16(allocator: std.mem.Allocator) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_6 = b.id();
    const c_9 = b.id();
    const c_um1 = b.id();
    const c_f16_0 = b.id();
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_0, 0 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_1, 1 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_2, 2 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_3, 3 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_4, 4 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_5, 5 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_6, 6 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_9, 9 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_um1, 0xFFFF_FFFF });
    try b.emit(&b.types, Op.Constant, &.{ t_f16, c_f16_0, 0 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_r_f16 = b.id();
    const t_s_f16 = b.id();
    const t_p_s_f16 = b.id();
    const t_p_f16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f16, t_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f16, t_r_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f16, SC.PhysicalStorageBuffer, t_s_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f16, SC.PhysicalStorageBuffer, t_f16 });

    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 0, Dec.Offset, 0 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 1, Dec.Offset, 8 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 2, Dec.Offset, 16 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 3, Dec.Offset, 20 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 4, Dec.Offset, 24 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 5, Dec.Offset, 28 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 6, Dec.Offset, 32 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 7, Dec.Offset, 36 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const v_gid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_gid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_gid, Dec.BuiltIn, BI.GlobalInvocationId });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_gid, v_pc });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 256, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    try b.emit(&b.body, Op.Label, &.{b.id()});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const x_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const col_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const H = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_2);
    const W = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const C = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_4);
    const h_start = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_5);
    const cur_h = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_6);

    const gid_v = b.id();
    const gx = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, gid_v, v_gid });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, gx, gid_v, 0 });

    const hw = try b.imul(t_u32, cur_h, W);
    const k9c = try b.imul(t_u32, c_9, C);
    const tot = try b.imul(t_u32, hw, k9c);
    const ok = try b.ult(t_bool, gx, tot);
    const lbl_t = b.id();
    const lbl_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ ok, lbl_t, lbl_m });
    try b.emit(&b.body, Op.Label, &.{lbl_t});
    {
        const p_x = b.id();
        const p_col = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_x, x_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f16, p_col, col_addr });

        const px = try b.udiv(t_u32, gx, k9c);
        const kc = try b.umod(t_u32, gx, k9c);
        const r = try b.udiv(t_u32, px, W);
        const f = try b.umod(t_u32, px, W);
        const t = try b.iadd(t_u32, h_start, r);
        const k = try b.udiv(t_u32, kc, C);
        const c = try b.umod(t_u32, kc, C);
        const ky = try b.udiv(t_u32, k, c_3);
        const kx = try b.umod(t_u32, k, c_3);

        const iy_u = try b.iadd(t_u32, try b.iadd(t_u32, t, ky), c_um1);
        const ix_u = try b.iadd(t_u32, try b.iadd(t_u32, f, kx), c_um1);

        const in_y = try b.ult(t_bool, iy_u, H);
        const in_x = try b.ult(t_bool, ix_u, W);
        const in_b = b.id();
        try b.emit(&b.body, 167, &.{ t_bool, in_b, in_y, in_x }); // LogicalAnd

        const lbl_in = b.id();
        const lbl_out = b.id();
        const lbl_end = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_end, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ in_b, lbl_in, lbl_out });

        try b.emit(&b.body, Op.Label, &.{lbl_in});
        const src_idx = try b.iadd(t_u32, try b.imul(t_u32, try b.iadd(t_u32, try b.imul(t_u32, iy_u, W), ix_u), C), c);
        const ps = b.id();
        const vs = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, ps, p_x, c_0, src_idx });
        try b.emit(&b.body, Op.Load, &.{ t_f32, vs, ps, 2, 4 });
        const v16 = try b.fconv(t_f16, vs);
        const pc_in = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f16, pc_in, p_col, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ pc_in, v16, 2, 2 });
        try b.emit(&b.body, Op.Branch, &.{lbl_end});

        try b.emit(&b.body, Op.Label, &.{lbl_out});
        const pc_out = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f16, pc_out, p_col, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ pc_out, c_f16_0, 2, 2 });
        try b.emit(&b.body, Op.Branch, &.{lbl_end});

        try b.emit(&b.body, Op.Label, &.{lbl_end});
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_m});
    try b.emit(&b.body, Op.Label, &.{lbl_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

/// Emit GPU transposed-conv subphase im2col (f32 NHWC -> f16 [cur_h*W, n_ky*n_kx*C])
pub fn emitTconvIm2ColF16(allocator: std.mem.Allocator) ![]u32 {
    var b = SpvBuilder{ .a = allocator };
    defer b.deinit();

    try b.emit(&b.caps, Op.Capability, &.{Cap.Shader});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Float16});
    try b.emit(&b.caps, Op.Capability, &.{Cap.Int64});
    try b.emit(&b.caps, Op.Capability, &.{Cap.StorageBuffer16BitAccess});
    try b.emit(&b.caps, Op.Capability, &.{Cap.VulkanMemoryModel});
    try b.emit(&b.caps, Op.Capability, &.{Cap.PhysicalStorageBufferAddresses});
    try b.emit(&b.mem, Op.MemoryModel, &.{ 5348, 3 });

    const t_void = b.id();
    const t_bool = b.id();
    const t_u32 = b.id();
    const t_u64 = b.id();
    const t_f16 = b.id();
    const t_f32 = b.id();
    const t_v3u32 = b.id();
    const t_fn = b.id();
    try b.emit(&b.types, Op.TypeVoid, &.{t_void});
    try b.emit(&b.types, Op.TypeBool, &.{t_bool});
    try b.emit(&b.types, Op.TypeInt, &.{ t_u32, 32, 0 });
    try b.emit(&b.types, Op.TypeInt, &.{ t_u64, 64, 0 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f16, 16 });
    try b.emit(&b.types, Op.TypeFloat, &.{ t_f32, 32 });
    try b.emit(&b.types, Op.TypeVector, &.{ t_v3u32, t_u32, 3 });
    try b.emit(&b.types, Op.TypeFunction, &.{ t_fn, t_void });

    const c_0 = b.id();
    const c_1 = b.id();
    const c_2 = b.id();
    const c_3 = b.id();
    const c_4 = b.id();
    const c_5 = b.id();
    const c_6 = b.id();
    const c_7 = b.id();
    const c_8 = b.id();
    const c_9 = b.id();
    const c_10 = b.id();
    const c_f16_0 = b.id();
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_0, 0 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_1, 1 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_2, 2 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_3, 3 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_4, 4 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_5, 5 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_6, 6 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_7, 7 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_8, 8 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_9, 9 });
    try b.emit(&b.types, Op.Constant, &.{ t_u32, c_10, 10 });
    try b.emit(&b.types, Op.Constant, &.{ t_f16, c_f16_0, 0 });

    const t_r_f32 = b.id();
    const t_s_f32 = b.id();
    const t_p_s_f32 = b.id();
    const t_p_f32 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f32, t_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f32, Dec.ArrayStride, 4 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f32, t_r_f32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f32, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f32, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f32, SC.PhysicalStorageBuffer, t_s_f32 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f32, SC.PhysicalStorageBuffer, t_f32 });

    const t_r_f16 = b.id();
    const t_s_f16 = b.id();
    const t_p_s_f16 = b.id();
    const t_p_f16 = b.id();
    try b.emit(&b.types, Op.TypeRuntimeArray, &.{ t_r_f16, t_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_r_f16, Dec.ArrayStride, 2 });
    try b.emit(&b.types, Op.TypeStruct, &.{ t_s_f16, t_r_f16 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_s_f16, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_s_f16, 0, Dec.Offset, 0 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_s_f16, SC.PhysicalStorageBuffer, t_s_f16 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_f16, SC.PhysicalStorageBuffer, t_f16 });

    const t_pc = b.id();
    const t_p_pc = b.id();
    const t_p_pc_u64 = b.id();
    const t_p_pc_u32 = b.id();
    const v_pc = b.id();
    try b.emit(&b.types, Op.TypeStruct, &.{ t_pc, t_u64, t_u64, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32, t_u32 });
    try b.emit(&b.decor, Op.Decorate, &.{ t_pc, Dec.Block });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 0, Dec.Offset, 0 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 1, Dec.Offset, 8 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 2, Dec.Offset, 16 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 3, Dec.Offset, 20 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 4, Dec.Offset, 24 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 5, Dec.Offset, 28 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 6, Dec.Offset, 32 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 7, Dec.Offset, 36 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 8, Dec.Offset, 40 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 9, Dec.Offset, 44 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 10, Dec.Offset, 48 });
    try b.emit(&b.decor, Op.MemberDecorate, &.{ t_pc, 11, Dec.Offset, 52 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc, SC.PushConstant, t_pc });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u64, SC.PushConstant, t_u64 });
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_pc_u32, SC.PushConstant, t_u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_pc, v_pc, SC.PushConstant });

    const t_p_in_v3u32 = b.id();
    const v_gid = b.id();
    try b.emit(&b.types, Op.TypePointer, &.{ t_p_in_v3u32, SC.Input, t_v3u32 });
    try b.emit(&b.types, Op.Variable, &.{ t_p_in_v3u32, v_gid, SC.Input });
    try b.emit(&b.decor, Op.Decorate, &.{ v_gid, Dec.BuiltIn, BI.GlobalInvocationId });

    const fn_main = b.id();
    try b.emitStr(&b.entry, Op.EntryPoint, &.{ 5, fn_main }, "main", &.{ v_gid, v_pc });
    try b.emit(&b.modes, Op.ExecutionMode, &.{ fn_main, 17, 256, 1, 1 });

    try b.emit(&b.body, Op.Function, &.{ t_void, fn_main, 0, t_fn });
    try b.emit(&b.body, Op.Label, &.{b.id()});

    const loadPc = struct {
        fn go(bb: *SpvBuilder, t_p: u32, t_v: u32, vp: u32, ic: u32) !u32 {
            const p = bb.id();
            const v = bb.id();
            try bb.emit(&bb.body, Op.AccessChain, &.{ t_p, p, vp, ic });
            try bb.emit(&bb.body, Op.Load, &.{ t_v, v, p });
            return v;
        }
    }.go;

    const x_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_0);
    const col_addr = try loadPc(&b, t_p_pc_u64, t_u64, v_pc, c_1);
    const H = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_2);
    const W = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_3);
    const C = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_4);
    const h_start = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_5);
    const cur_h = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_6);
    const n_ky = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_7);
    const n_kx = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_8);
    const dy0_u = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_9);
    const dx0_u = try loadPc(&b, t_p_pc_u32, t_u32, v_pc, c_10);

    const gid_v = b.id();
    const gx = b.id();
    try b.emit(&b.body, Op.Load, &.{ t_v3u32, gid_v, v_gid });
    try b.emit(&b.body, Op.CompositeExtract, &.{ t_u32, gx, gid_v, 0 });

    const hw = try b.imul(t_u32, cur_h, W);
    const k_sub = try b.imul(t_u32, try b.imul(t_u32, n_ky, n_kx), C);
    const tot = try b.imul(t_u32, hw, k_sub);
    const ok = try b.ult(t_bool, gx, tot);
    const lbl_t = b.id();
    const lbl_m = b.id();
    try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_m, 0 });
    try b.emit(&b.body, Op.BranchConditional, &.{ ok, lbl_t, lbl_m });
    try b.emit(&b.body, Op.Label, &.{lbl_t});
    {
        const p_x = b.id();
        const p_col = b.id();
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f32, p_x, x_addr });
        try b.emit(&b.body, Op.ConvertUToPtr, &.{ t_p_s_f16, p_col, col_addr });

        const px = try b.udiv(t_u32, gx, k_sub);
        const kc = try b.umod(t_u32, gx, k_sub);
        const r = try b.udiv(t_u32, px, W);
        const tx = try b.umod(t_u32, px, W);
        const ty = try b.iadd(t_u32, h_start, r);
        const k = try b.udiv(t_u32, kc, C);
        const c = try b.umod(t_u32, kc, C);
        const iy_i = try b.udiv(t_u32, k, n_kx);
        const ix_i = try b.umod(t_u32, k, n_kx);

        const iy_base = try b.iadd(t_u32, ty, dy0_u);
        const iy_u = b.id();
        try b.emit(&b.body, 130, &.{ t_u32, iy_u, iy_base, iy_i }); // OpISub = 130
        const ix_base = try b.iadd(t_u32, tx, dx0_u);
        const ix_u = b.id();
        try b.emit(&b.body, 130, &.{ t_u32, ix_u, ix_base, ix_i }); // OpISub = 130

        const in_y = try b.ult(t_bool, iy_u, H);
        const in_x = try b.ult(t_bool, ix_u, W);
        const in_b = b.id();
        try b.emit(&b.body, 167, &.{ t_bool, in_b, in_y, in_x }); // LogicalAnd

        const lbl_in = b.id();
        const lbl_out = b.id();
        const lbl_end = b.id();
        try b.emit(&b.body, Op.SelectionMerge, &.{ lbl_end, 0 });
        try b.emit(&b.body, Op.BranchConditional, &.{ in_b, lbl_in, lbl_out });

        try b.emit(&b.body, Op.Label, &.{lbl_in});
        const src_idx = try b.iadd(t_u32, try b.imul(t_u32, try b.iadd(t_u32, try b.imul(t_u32, iy_u, W), ix_u), C), c);
        const ps = b.id();
        const vs = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f32, ps, p_x, c_0, src_idx });
        try b.emit(&b.body, Op.Load, &.{ t_f32, vs, ps, 2, 4 });
        const v16 = try b.fconv(t_f16, vs);
        const pc_in = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f16, pc_in, p_col, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ pc_in, v16, 2, 2 });
        try b.emit(&b.body, Op.Branch, &.{lbl_end});

        try b.emit(&b.body, Op.Label, &.{lbl_out});
        const pc_out = b.id();
        try b.emit(&b.body, Op.AccessChain, &.{ t_p_f16, pc_out, p_col, c_0, gx });
        try b.emit(&b.body, Op.Store, &.{ pc_out, c_f16_0, 2, 2 });
        try b.emit(&b.body, Op.Branch, &.{lbl_end});

        try b.emit(&b.body, Op.Label, &.{lbl_end});
    }
    try b.emit(&b.body, Op.Branch, &.{lbl_m});
    try b.emit(&b.body, Op.Label, &.{lbl_m});
    try b.emit(&b.body, Op.Return, &.{});
    try b.emit(&b.body, Op.FunctionEnd, &.{});
    return b.finalize();
}

test "vae spirv shaders valid" {
    const a = std.testing.allocator;
    const s1 = try emitSnakeBetaF32(a);
    defer a.free(s1);
    try std.testing.expectEqual(@as(u32, 0x07230203), s1[0]);
    const s2 = try emitIm2Col3x3F16(a);
    defer a.free(s2);
    try std.testing.expectEqual(@as(u32, 0x07230203), s2[0]);
    const s3 = try emitTconvIm2ColF16(a);
    defer a.free(s3);
    try std.testing.expectEqual(@as(u32, 0x07230203), s3[0]);
    const s4 = try emitWmmaGemm(a, .q4_planar);
    defer a.free(s4);
    try std.testing.expectEqual(@as(u32, 0x07230203), s4[0]);
    for ([_]WeightKind{ .iron_int4, .q8_planar, .q4_planar }) |wk| {
        const sn16 = try emitWmmaGemmN16(a, wk);
        defer a.free(sn16);
        try std.testing.expectEqual(@as(u32, 0x07230203), sn16[0]);
    }
}
