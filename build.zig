const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{ .preferred_optimize_mode = .fast });

    // Shared TriHelix library module (`@import("trihelix")`)
    const lib_mod = b.addModule("trihelix", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (target.result.os.tag == .windows) {
        lib_mod.linkSystemLibrary("kernel32", .{});
        lib_mod.linkSystemLibrary("ws2_32", .{});
        lib_mod.linkSystemLibrary("crypt32", .{});
    }

    // 1. Inference Engine CLI (`trihelix`)
    const engine_mod = b.createModule(.{
        .root_source_file = b.path("src/main_engine.zig"),
        .target = target,
        .optimize = optimize,
        .strip = (optimize != .debug),
        .link_libc = true,
        .imports = &.{
            .{ .name = "trihelix", .module = lib_mod },
        },
    });
    if (target.result.os.tag == .windows) {
        engine_mod.linkSystemLibrary("kernel32", .{});
        engine_mod.linkSystemLibrary("ws2_32", .{});
        engine_mod.linkSystemLibrary("crypt32", .{});
    }
    const engine_exe = b.addExecutable(.{
        .name = "trihelix",
        .root_module = engine_mod,
        .use_llvm = true,
    });
    b.installArtifact(engine_exe);

    // Host unit tests (no NPU hardware required)
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    if (target.result.os.tag == .windows) {
        test_mod.linkSystemLibrary("kernel32", .{});
        test_mod.linkSystemLibrary("ws2_32", .{});
        test_mod.linkSystemLibrary("crypt32", .{});
    }
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = test_mod, .use_llvm = true }));
    const test_step = b.step("test", "Run TriHelix host ABI, runtime, and OpenAI server unit tests");
    test_step.dependOn(&tests.step);
}
