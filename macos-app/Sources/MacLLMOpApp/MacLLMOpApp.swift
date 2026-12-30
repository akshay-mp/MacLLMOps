import AppKit
import MacLLMOpCore
import SwiftUI

@main
struct MacLLMOpApp: App {
    @NSApplicationDelegateAdaptor(AppLifecycleDelegate.self) private var delegate
    @State private var appState = AppState()

    var body: some Scene {
        WindowGroup("MacLLMOp") {
            MainShellView()
                .environment(appState)
                .frame(minWidth: 480, minHeight: 320)
                .task {
                    delegate.appState = appState
                    await appState.startBridgeAndLoad()
                    if let snapIdx = CommandLine.arguments.firstIndex(of: "--snapshot-dir"),
                       snapIdx + 1 < CommandLine.arguments.count {
                        let outDir = URL(fileURLWithPath: CommandLine.arguments[snapIdx + 1])
                        await Self.renderSnapshots(appState: appState, to: outDir)
                        await appState.stopBridge()
                        NSApp.terminate(nil)
                    }
                }
        }
        .defaultSize(width: 1200, height: 780)
        .windowStyle(.titleBar)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("New Verified Goal") {
                    appState.selectedSection = .runs
                    appState.showNewGoalSheet = true
                }
                .keyboardShortcut("n", modifiers: .command)
            }
            CommandMenu("Navigate") {
                ForEach(NavSection.allCases) { section in
                    Button(section.rawValue) {
                        appState.selectedSection = section
                    }
                    .keyboardShortcut(section.shortcutKey, modifiers: .command)
                }
                Divider()
                Button("Quick Command Palette") {
                    appState.showQuickPalette = true
                }
                .keyboardShortcut("k", modifiers: .command)
                Button("Refresh Telemetry") {
                    Task { await appState.refreshAll() }
                }
                .keyboardShortcut("r", modifiers: .command)
            }
        }

        MenuBarExtra("MacLLMOp", systemImage: "cpu") {
            MenuBarContentView()
                .environment(appState)
        }
        .menuBarExtraStyle(.menu)
    }

    @MainActor
    private static func renderSnapshots(appState: AppState, to dir: URL) async {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let views: [(String, NavSection, DashboardMode, NSSize, NSAppearance.Name)] = [
            ("01_dashboard_before_after.png", .dashboard, .beforeAfter, NSSize(width: 1200, height: 780), .aqua),
            ("02_dashboard_usage.png", .dashboard, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("03_models_local.png", .models, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("04_optimize.png", .optimize, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("05_harnesses.png", .harnesses, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("06_runs.png", .runs, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("07_security.png", .security, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("08_dashboard_dark.png", .dashboard, .usage, NSSize(width: 1200, height: 780), .darkAqua),
            ("09_compact_480x320.png", .dashboard, .usage, NSSize(width: 480, height: 320), .aqua),
        ]
        for (filename, section, mode, size, appearanceName) in views {
            appState.selectedSection = section
            appState.dashboardMode = mode
            let rootView = MainShellView()
                .environment(appState)
                .frame(width: size.width, height: size.height)
            let hosting = NSHostingView(rootView: rootView)
            hosting.frame = NSRect(origin: .zero, size: size)
            hosting.appearance = NSAppearance(named: appearanceName)
            let win = NSWindow(
                contentRect: NSRect(origin: .zero, size: size),
                styleMask: [.titled, .closable, .resizable],
                backing: .buffered,
                defer: false
            )
            win.appearance = NSAppearance(named: appearanceName)
            win.contentView = hosting
            hosting.layoutSubtreeIfNeeded()
            try? await Task.sleep(for: .milliseconds(250))
            hosting.layoutSubtreeIfNeeded()
            guard let rep = hosting.bitmapImageRepForCachingDisplay(in: hosting.bounds) else { continue }
            hosting.cacheDisplay(in: hosting.bounds, to: rep)
            if let data = rep.representation(using: .png, properties: [:]) {
                try? data.write(to: dir.appendingPathComponent(filename))
            }
            win.orderOut(nil)
        }
    }
}

@MainActor
final class AppLifecycleDelegate: NSObject, NSApplicationDelegate {
    weak var appState: AppState?

    func applicationWillTerminate(_ notification: Notification) {
        appState?.stopBridgeSyncForTerminate()
    }
}

private struct MenuBarContentView: View {
    @Environment(AppState.self) private var appState

    var body: some View {
        Text(appState.bridgeConnected ? "MacLLMOp · \(appState.bridgeAddress)" : "MacLLMOp offline")
        if let usage = appState.dashboard?.usage {
            Text("\(MetricFormatting.compactTokens(usage.totalTokens)) · \(MetricFormatting.usd(usage.selectedEquivalentUsd)) saved")
        }
        if let active = appState.activeEndpoint {
            Text("Model: \(active.modelId)")
        }
        Divider()
        Button("Connect All Installed Harnesses...") {
            NSApp.activate(ignoringOtherApps: true)
            for window in NSApp.windows where window.canBecomeMain {
                window.makeKeyAndOrderFront(nil)
                break
            }
            appState.requestConnectAll(requiresConfirmation: true)
        }
        .disabled(!appState.bridgeConnected || appState.isConnectingAll)
        Button("Open MacLLMOp") {
            NSApp.activate(ignoringOtherApps: true)
            for window in NSApp.windows where window.canBecomeMain {
                window.makeKeyAndOrderFront(nil)
                break
            }
        }
        Divider()
        Button("Quit & Stop Bridge") {
            Task {
                await appState.stopBridge()
                NSApp.terminate(nil)
            }
        }
    }
}
