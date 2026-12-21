//! `trihelix-desktop` — Zero-console native Windows GUI entry point for TriHelix Studio.
//!
//! Built with `.subsystem = .Windows` on Windows so double-clicking `trihelix-desktop.exe`
//! opens the native Win32 + WebView2 window and system tray with zero console window flash.

const std = @import("std");
const zxdna = @import("trihelix");

pub fn main(init: std.process.Init) void {
    const args = init.minimal.args.toSlice(init.arena.allocator()) catch &.{};
    const sub_args: []const []const u8 = if (args.len > 1) args[1..] else &.{};
    zxdna.desktop.run(std.heap.c_allocator, init.io, sub_args) catch {
        std.process.exit(1);
    };
}
