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
        lib_mod.linkSystemLibrary("user32", .{});
        lib_mod.linkSystemLibrary("gdi32", .{});
        lib_mod.linkSystemLibrary("shell32", .{});
        lib_mod.linkSystemLibrary("ole32", .{});
        lib_mod.linkSystemLibrary("advapi32", .{});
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
        engine_mod.linkSystemLibrary("user32", .{});
        engine_mod.linkSystemLibrary("gdi32", .{});
        engine_mod.linkSystemLibrary("shell32", .{});
        engine_mod.linkSystemLibrary("ole32", .{});
        engine_mod.linkSystemLibrary("advapi32", .{});
    }
    const engine_exe = b.addExecutable(.{
        .name = "trihelix",
        .root_module = engine_mod,
        .use_llvm = true,
    });
    if (target.result.os.tag == .windows) {
        engine_exe.root_module.addWin32ResourceFile(.{
            .file = b.path("assets/trihelix.rc"),
        });
    }
    b.installArtifact(engine_exe);
    const engine_step = b.step("engine", "Build and install only the trihelix CLI engine binary");
    engine_step.dependOn(&b.addInstallArtifact(engine_exe, .{}).step);

    // 2. Native Zero-Console Desktop App (`trihelix-desktop` on Windows, optional alias on Linux)
    const desktop_mod = b.createModule(.{
        .root_source_file = b.path("src/main_desktop.zig"),
        .target = target,
        .optimize = optimize,
        .strip = (optimize != .debug),
        .link_libc = true,
        .imports = &.{
            .{ .name = "trihelix", .module = lib_mod },
        },
    });
    if (target.result.os.tag == .windows) {
        desktop_mod.linkSystemLibrary("kernel32", .{});
        desktop_mod.linkSystemLibrary("ws2_32", .{});
        desktop_mod.linkSystemLibrary("crypt32", .{});
        desktop_mod.linkSystemLibrary("user32", .{});
        desktop_mod.linkSystemLibrary("gdi32", .{});
        desktop_mod.linkSystemLibrary("shell32", .{});
        desktop_mod.linkSystemLibrary("ole32", .{});
        desktop_mod.linkSystemLibrary("advapi32", .{});
    }
    const desktop_exe = b.addExecutable(.{
        .name = "trihelix-desktop",
        .root_module = desktop_mod,
        .use_llvm = true,
    });
    if (target.result.os.tag == .windows) {
        desktop_exe.subsystem = .windows;
        desktop_exe.root_module.addWin32ResourceFile(.{
            .file = b.path("assets/trihelix.rc"),
        });
    }
    b.installArtifact(desktop_exe);
    const desktop_step = b.step("desktop", "Build and install only the trihelix-desktop binary");
    desktop_step.dependOn(&b.addInstallArtifact(desktop_exe, .{}).step);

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
        test_mod.linkSystemLibrary("user32", .{});
        test_mod.linkSystemLibrary("gdi32", .{});
        test_mod.linkSystemLibrary("shell32", .{});
        test_mod.linkSystemLibrary("ole32", .{});
        test_mod.linkSystemLibrary("advapi32", .{});
    }
    const tests = b.addRunArtifact(b.addTest(.{ .root_module = test_mod, .use_llvm = true }));
    const test_step = b.step("test", "Run TriHelix host ABI, runtime, and OpenAI server unit tests");
    test_step.dependOn(&tests.step);
}
