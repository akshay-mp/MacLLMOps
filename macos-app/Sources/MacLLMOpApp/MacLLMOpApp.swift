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
                .disabled(appState.isRuntimeBusy)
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
                .disabled(appState.isRuntimeBusy)
            }
            CommandMenu("Model") {
                Menu("Switch Active Model") {
                    let switchable = appState.localModels.filter {
                        ModelAutoSetupPolicy.shouldAutoSetup($0) && $0.profileVerified == true
                    }
                    if switchable.isEmpty {
                        Button("No verified conversational models installed") {}
                            .disabled(true)
                    } else {
                        ForEach(switchable) { entry in
                            Button(entry.isActive ? "\(entry.name) (Active)" : entry.name) {
                                guard !appState.isRuntimeBusy else { return }
                                Task { _ = await appState.onboardAndSyncModel(entry) }
                            }
                            .disabled(appState.isRuntimeBusy || entry.isActive || appState.servingModelIds.contains(entry.id))
                        }
                    }
                }
                Divider()
                Button("Models") {
                    appState.selectedSection = .models
                }
                Button("Optimize Active Model") {
                    appState.tuningModelId = nil
                    appState.selectedSection = .optimize
                }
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
        let views: [(String, NavSection, ModelsSubtab, DashboardMode, NSSize, NSAppearance.Name)] = [
            ("01_dashboard_before_after.png", .dashboard, .local, .beforeAfter, NSSize(width: 1200, height: 780), .aqua),
            ("02_dashboard_usage.png", .dashboard, .local, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("03_models_local.png", .models, .local, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("03_models_huggingface.png", .models, .huggingface, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("04_optimize.png", .optimize, .local, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("05_harnesses.png", .harnesses, .local, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("06_runs.png", .runs, .local, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("07_security.png", .security, .local, .usage, NSSize(width: 1200, height: 780), .aqua),
            ("08_dashboard_dark.png", .dashboard, .local, .usage, NSSize(width: 1200, height: 780), .darkAqua),
            ("09_compact_480x320.png", .dashboard, .local, .usage, NSSize(width: 480, height: 320), .aqua),
            ("10_security_compact.png", .security, .local, .usage, NSSize(width: 480, height: 320), .aqua),
        ]
        for (filename, section, subtab, mode, size, appearanceName) in views {
            appState.selectedSection = section
            appState.modelsSubtab = subtab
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

    private var activeModelName: String {
        let activeId = appState.activeEndpoint?.modelId.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if activeId.isEmpty { return "No active model" }
        if let entry = appState.localModels.first(where: { $0.id == activeId || $0.name == activeId }) {
            return entry.name
        }
        return activeId
    }

    private var activeModelEntry: LocalModelEntry? {
        let activeId = appState.activeEndpoint?.modelId.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !activeId.isEmpty else { return nil }
        return appState.localModels.first { $0.id == activeId || $0.name == activeId }
    }

    private var engineStatusLabel: String {
        let runtime = appState.dashboard?.hardwareRuntime
        let runtimeState = runtime?.ojasrunOnline == true ? runtime?.runtime?.state : nil
        let isLive = runtime?.ojasrunOnline == true && runtimeState?.lowercased() == "running"
        let progress = appState.setupProgressText?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return EngineOperationalPresentation.state(
            runtimeState: runtimeState,
            isLive: isLive,
            setupInProgress: appState.isRuntimeBusy || !progress.isEmpty,
            activeModelId: appState.activeEndpoint?.modelId ?? "",
            profileVerified: activeModelEntry?.profileVerified
        ).label
    }

    private var memorySummary: String {
        guard let hardware = appState.dashboard?.hardwareRuntime.hardware else {
            return "Memory: unavailable"
        }
        if let free = hardware.reclaimableRamGb {
            if let total = hardware.totalRamGb {
                return String(format: "Memory: %.1f / %.0f GB estimated available", free, total)
            }
            return String(format: "Memory: %.1f GB estimated available", free)
        }
        if let total = hardware.totalRamGb {
            return String(format: "Memory: %d GB unified (available unmeasured)", Int(total.rounded()))
        }
        return "Memory: unmeasured"
    }

    var body: some View {
        Text(appState.bridgeConnected ? "MacLLMOp · Connected" : "MacLLMOp offline")
        Text("Model: \(activeModelName) · \(engineStatusLabel)")
            .lineLimit(2)
        Text(memorySummary)
            .font(.caption)
        if let progress = appState.setupProgressText?.trimmingCharacters(in: .whitespacesAndNewlines), !progress.isEmpty {
            Text("Setup in progress: \(progress)")
        }
        if let usage = appState.dashboard?.usage {
            Text("\(MetricFormatting.compactTokens(usage.totalTokens)) local tokens · \(CostPresentation.estimatedCloudCostTitle): \(MetricFormatting.usd(usage.selectedEquivalentUsd))")
        }
        Divider()
        Menu("Switch Active Model") {
            let switchable = appState.localModels.filter {
                ModelAutoSetupPolicy.shouldAutoSetup($0) && $0.profileVerified == true
            }
            if switchable.isEmpty {
                Button("No verified conversational models installed") {}
                    .disabled(true)
            } else {
                ForEach(switchable) { entry in
                    Button(entry.isActive ? "\(entry.name) (Active)" : entry.name) {
                        guard !appState.isRuntimeBusy else { return }
                        Task { _ = await appState.onboardAndSyncModel(entry) }
                    }
                    .disabled(appState.isRuntimeBusy || entry.isActive || appState.servingModelIds.contains(entry.id))
                }
            }
        }
        .disabled(appState.isRuntimeBusy)
        Button("Open Models") {
            showMainWindow(section: .models)
        }
        Divider()
        Button("Connect All Installed Harnesses...") {
            showMainWindow()
            appState.requestConnectAll(requiresConfirmation: true)
        }
        .disabled(!appState.bridgeConnected || appState.isConnectingAll || appState.isRuntimeBusy)
        Button("Open MacLLMOp") {
            showMainWindow()
        }
        Divider()
        Button("Quit & Stop Bridge") {
            Task {
                await appState.stopBridge()
                NSApp.terminate(nil)
            }
        }
    }

    private func showMainWindow(section: NavSection? = nil) {
        if let section { appState.selectedSection = section }
        NSApp.activate(ignoringOtherApps: true)
        for window in NSApp.windows where window.canBecomeMain {
            window.makeKeyAndOrderFront(nil)
            break
        }
    }
}
