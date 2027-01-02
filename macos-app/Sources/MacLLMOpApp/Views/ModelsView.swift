import MacLLMOpCore
import SwiftUI

private struct ModelsLibraryGroup: Identifiable {
    let id: String
    let title: String
    let entries: [LocalModelEntry]
}

struct ModelsView: View {
    @Environment(AppState.self) private var appState
    @State private var manualRepoId = ""
    @State private var showNarrowInspector = false
    @State private var showOnboardLogTail = false
    @State private var librarySearch = ""
    @State private var libraryFilter: ModelLibraryFilter = .all
    @State private var showStorageSheet = false
    @State private var expandedProgressDetails: Set<String> = []

    private var selectedLocal: LocalModelEntry? {
        appState.visibleLocalModels.first { $0.id == appState.selectedModelEntryId } ?? appState.visibleLocalModels.first
    }

    var body: some View {
        @Bindable var state = appState

        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth
            VStack(spacing: 0) {
                // Header
                HStack(spacing: 12) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Models")
                            .font(.title2.weight(.semibold))
                        Text("Pick a local model or download from Hugging Face Hub with Apple Silicon fit checks.")
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                            .lineLimit(1)
                    }
                    Spacer()
                    Picker("Source", selection: $state.modelsSubtab) {
                        Text("Local Library (\(appState.localModels.count))").tag(ModelsSubtab.local)
                        Text("Hugging Face Hub").tag(ModelsSubtab.huggingface)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .accessibilityLabel("Model source")
                    .frame(width: narrow ? 220 : 280)
                }
                .padding(.horizontal, narrow ? 12 : 22)
                .padding(.vertical, 14)
                .background(HarnessPalette.canvas)

                Divider()

                // Persistent active download strip visible on BOTH tabs
                if !appState.hfDownloads.isEmpty && appState.modelsSubtab == .local {
                    downloadsBanner
                        .padding(.horizontal, narrow ? 12 : 16)
                        .padding(.vertical, 8)
                    Divider()
                }

                // Persistent model-specific setup cards remain visible on both tabs.
                if !appState.setupProgressByModelId.isEmpty {
                    setupProgressSection
                        .padding(.horizontal, narrow ? 12 : 16)
                        .padding(.vertical, 8)
                    Divider()
                }

                // Queued post-download optimization banner (legacy compatibility)
                if appState.modelsSubtab == .local,
                   let pendingId = appState.pendingVerifyModelId,
                   let pendingEntry = appState.localModels.first(where: { $0.id == pendingId }) {
                    HStack(spacing: 10) {
                        Image(systemName: "clock.badge.checkmark")
                            .foregroundStyle(HarnessPalette.accentText)
                        Text("\(pendingEntry.name) downloaded while the engine was busy and is queued for optimization.")
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkPrimary)
                            .lineLimit(2)
                        Spacer()
                        Button("Optimize & Add Now") {
                            Task { _ = await appState.onboardAndSyncModel(pendingEntry) }
                        }
                        .buttonStyle(PrimaryActionButtonStyle(compact: true))
                        .disabled(appState.servingModelIds.contains(pendingEntry.id))
                        Button("Dismiss") {
                            appState.pendingVerifyModelId = nil
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    .padding(.horizontal, narrow ? 12 : 16)
                    .padding(.vertical, 8)
                    .background(HarnessPalette.surface)
                    Divider()
                }

                if appState.modelsSubtab == .local {
                    localLibraryView(narrow: narrow)
                } else {
                    huggingFaceView(state: state, narrow: narrow)
                }
            }
            .sheet(isPresented: $showNarrowInspector) {
                if let entry = selectedLocal {
                    VStack(spacing: 0) {
                        HStack {
                            Text(entry.name)
                                .font(.headline)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer()
                            Button("Close") {
                                showNarrowInspector = false
                            }
                            .keyboardShortcut(.cancelAction)
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 12)
                        Divider()
                        ScrollView {
                            localInspector(entry)
                                .padding(16)
                        }
                    }
                    .frame(minWidth: 380, idealWidth: 440, minHeight: 420)
                }
            }
            .sheet(isPresented: $showStorageSheet) {
                storageSheet
            }
        }
    }

    private var downloadsBanner: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(appState.hfDownloads.prefix(3)) { job in
                downloadProgressRow(job, compact: true)
            }
            if appState.hfDownloads.count > 3 {
                HStack {
                    Spacer()
                    Button("Show all (\(appState.hfDownloads.count)) in Hugging Face Hub") {
                        appState.modelsSubtab = .huggingface
                    }
                    .buttonStyle(.link)
                    .font(.caption)
                }
            }
        }
    }

    private func downloadProgressRow(_ job: HFDownloadJob, compact: Bool) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                if job.status == "downloading" && job.progressPercent == nil {
                    ProgressView().controlSize(.small)
                }
                Text(job.repoId)
                    .font((compact ? Font.caption : Font.callout).monospaced().weight(.medium))
                    .lineLimit(1)
                Spacer()
                if let pct = job.progressPercent, job.status == "downloading" {
                    Text(String(format: "%.0f%%", pct))
                        .font(.caption2.monospacedDigit().weight(.semibold))
                        .foregroundStyle(HarnessPalette.accentText)
                }
                if job.keepAwake == true && job.status == "downloading" {
                    StatusPill(label: "Awake", tone: .accent, showDot: false)
                }
                StatusPill.forStatus(job.status)
                if job.status == "downloading" {
                    Button("Cancel") {
                        Task { await appState.cancelHFDownload(jobId: job.jobId) }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(compact ? .mini : .small)
                }
            }
            if job.status == "downloading" {
                if let pct = job.progressPercent {
                    ProgressView(value: pct, total: 100.0)
                        .tint(HarnessPalette.accentBlue)
                } else {
                    ProgressView()
                        .progressViewStyle(.linear)
                        .tint(HarnessPalette.accentBlue)
                }
            }
            let metaParts: [String] = [
                job.downloadedLabel,
                job.etaLabel,
                job.elapsedSeconds.map { String(format: "%.0fs elapsed", $0) },
            ].compactMap { $0 }
            if !metaParts.isEmpty {
                Text(metaParts.joined(separator: " · "))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
            } else if !compact {
                Text(job.logTail.isEmpty ? job.destDir : job.logTail)
                    .font(.caption2.monospaced())
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .lineLimit(1)
            }
        }
    }

    // MARK: - Local Library

    private func localLibraryView(narrow: Bool) -> some View {
        Group {
            if narrow {
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack {
                            Text("Discovered models")
                                .font(.headline)
                            Spacer()
                            Button("+ Add & Optimize Model") {
                                Task { await appState.addLocalModelFolder() }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(appState.hasConflictingForUI)
                        }
                        libraryControls
                        let models = filteredLocalModels
                        if appState.visibleLocalModels.isEmpty {
                            localEmptyState
                        } else if models.isEmpty {
                            noFilterMatchState
                        } else {
                            ForEach(groupedModels(models)) { group in
                                VStack(alignment: .leading, spacing: 6) {
                                    Text(group.title)
                                        .font(.caption.weight(.semibold))
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                        .padding(.top, 4)
                                    ForEach(group.entries) { entry in
                                        Button {
                                            appState.selectedModelEntryId = entry.id
                                            showNarrowInspector = true
                                        } label: {
                                            localModelRow(entry)
                                        }
                                        .buttonStyle(.plain)
                                    }
                                }
                            }
                        }
                    }
                    .padding(12)
                }
            } else {
                HStack(spacing: 0) {
                    VStack(spacing: 0) {
                        HStack {
                            Text("On this Mac")
                                .font(.headline)
                            Spacer()
                            Button("+ Add & Optimize Model") {
                                Task { await appState.addLocalModelFolder() }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(appState.hasConflictingForUI)
                        }
                        .padding(12)
                        libraryControls
                            .padding(.horizontal, 12)
                            .padding(.bottom, 8)
                        Divider()
                        let models = filteredLocalModels
                        if appState.visibleLocalModels.isEmpty {
                            ScrollView { localEmptyState.padding(12) }
                        } else if models.isEmpty {
                            ScrollView { noFilterMatchState.padding(12) }
                        } else {
                            List(selection: Binding(
                                get: { appState.selectedModelEntryId },
                                set: { appState.selectedModelEntryId = $0 }
                            )) {
                                ForEach(groupedModels(models)) { group in
                                    Section(group.title) {
                                        ForEach(group.entries) { entry in
                                            localModelRow(entry)
                                                .tag(entry.id)
                                                .listRowInsets(EdgeInsets(top: 6, leading: 10, bottom: 6, trailing: 10))
                                        }
                                    }
                                }
                            }
                            .listStyle(.inset)
                        }
                    }
                    .frame(width: 340)

                    Divider()

                    ScrollView {
                        if let entry = selectedLocal {
                            localInspector(entry)
                                .padding(22)
                        } else {
                            localEmptyState
                                .padding(32)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }
    }

    private var libraryControls: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                TextField("Search models...", text: Binding(
                    get: { librarySearch },
                    set: { librarySearch = $0 }
                ))
                .textFieldStyle(.roundedBorder)
                Button {
                    showStorageSheet = true
                } label: {
                    Label("Storage", systemImage: "internaldrive")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(ModelLibraryFilter.allCases) { filter in
                        Button("\(filter.title) \(filterCount(filter))") {
                            libraryFilter = filter
                        }
                        .buttonStyle(SelectionChipStyle(selected: libraryFilter == filter))
                    }
                }
            }
        }
    }

    private var filteredLocalModels: [LocalModelEntry] {
        appState.visibleLocalModels.filter { entry in
            guard ModelLibraryQuery.matches(entry: entry, query: librarySearch) else { return false }
            let status = lifecycleStatus(for: entry)
            return libraryFilter.matches(status: status, isDownloading: isDownloading(entry))
        }
    }

    private func filterCount(_ filter: ModelLibraryFilter) -> Int {
        appState.visibleLocalModels.filter {
            ModelLibraryQuery.matches(entry: $0, query: librarySearch)
                && filter.matches(status: lifecycleStatus(for: $0), isDownloading: isDownloading($0))
        }.count
    }

    private func groupedModels(_ models: [LocalModelEntry]) -> [ModelsLibraryGroup] {
        let conversational = models.filter { ModelAssetClassifier.kind(for: $0) == .conversational }
        let others = models.filter { ModelAssetClassifier.kind(for: $0) != .conversational }
        var result: [ModelsLibraryGroup] = []
        if !conversational.isEmpty {
            result.append(ModelsLibraryGroup(id: "conversational", title: "My Models", entries: conversational))
        }
        if !others.isEmpty {
            result.append(ModelsLibraryGroup(id: "other", title: "Other Local Assets", entries: others))
        }
        return result
    }

    private var noFilterMatchState: some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text("No models match this search or filter.")
                    .font(.callout.weight(.medium))
                Text("Clear the search or choose All to see every model.")
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func isDownloading(_ entry: LocalModelEntry) -> Bool {
        let entryKey = ModelSetupIdentity.normalizeRepoId(entry.id)
        return appState.hfDownloads.contains { job in
            guard job.status == "downloading" else { return false }
            if ModelSetupIdentity.normalizeRepoId(job.repoId) == entryKey { return true }
            guard let path = entry.path, ModelSetupIdentity.isFilesystemPath(job.destDir) else { return false }
            return ModelSetupIdentity.normalizePath(job.destDir) == ModelSetupIdentity.normalizePath(path)
        }
    }

    private func lifecycleStatus(for entry: LocalModelEntry) -> ModelLifecycleStatus {
        let progress = appState.setupProgress(for: entry.id)
        let summary = appState.setupSyncSummary(for: entry.id)
        let syncAttention = progress == nil && (summary?.needsAttention == true)
        return ModelLifecycleClassifier.status(
            for: entry,
            progress: progress,
            isDownloading: isDownloading(entry),
            syncNeedsAttention: syncAttention
        )
    }

    private func lifecycleTone(_ status: ModelLifecycleStatus) -> StatusPill.Tone {
        switch status {
        case .downloading, .optimizing, .active: return .accent
        case .queued: return .warning
        case .ready, .running: return .verified
        case .needsSetup, .unsupported: return .neutral
        case .needsAttention: return .warning
        }
    }

    private var localEmptyState: some View {
        SurfacePanel(padding: 20) {
            VStack(alignment: .leading, spacing: 10) {
                Text("No local models found yet")
                    .font(.headline)
                Text("Download a quantized MLX/GGUF model from Hugging Face Hub or add an existing model directory on this Mac.")
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                HStack(spacing: 8) {
                    Button("Browse Hugging Face Hub") {
                        appState.modelsSubtab = .huggingface
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                    Button("+ Add & Optimize Model") {
                        Task { await appState.addLocalModelFolder() }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func localModelRow(_ entry: LocalModelEntry) -> some View {
        let status = lifecycleStatus(for: entry)
        let progress = appState.setupProgress(for: entry.id)
        return HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(entry.name)
                        .font(.callout.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if entry.isActive && status != .active {
                        StatusPill(label: "Active", tone: .accent, showDot: false)
                    }
                }
                HStack(spacing: 6) {
                    Text(entry.format + (entry.quantization.map { " · \($0)" } ?? ""))
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Text("·")
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Text(MetricFormatting.gigabytes(entry.sizeGb))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                if let progress, progress.state.isActive || progress.state.isTerminalProblem {
                    Text(progress.summaryText)
                        .font(.caption2)
                        .foregroundStyle(progress.state.isTerminalProblem ? HarnessPalette.statusDanger : HarnessPalette.accentText)
                        .lineLimit(1)
                }
            }
            Spacer()
            StatusPill(label: status.label, tone: lifecycleTone(status), showDot: false)
        }
        .padding(.vertical, 2)
    }

    private func localInspector(_ entry: LocalModelEntry) -> some View {
        let wiredGb = appState.dashboard?.hardwareRuntime.hardware.wiredLimitMb.flatMap { $0 > 0 ? Double($0) / 1024.0 : nil }
        return VStack(alignment: .leading, spacing: 18) {
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    let status = lifecycleStatus(for: entry)
                    HStack(spacing: 8) {
                        Text(entry.name)
                            .font(.title3.weight(.semibold))
                            .textSelection(.enabled)
                        StatusPill(label: status.label, tone: lifecycleTone(status), showDot: false)
                        if entry.isActive && status != .active {
                            StatusPill(label: "Active", tone: .accent, showDot: false)
                        }
                    }
                    Text("Source: \(entry.source.replacingOccurrences(of: "_", with: " "))")
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
            }

            // Action buttons (context-aware for this exact model)
            let isServing = appState.servingModelIds.contains(entry.id)
            let progress = appState.setupProgress(for: entry.id)
            let action = ModelPrimaryActionResolver.primaryAction(
                for: entry,
                progress: progress,
                isDownloading: isDownloading(entry),
                onboarding: appState.setupOnboardResult(for: entry.id)
            )
            let actionActive = isServing || progress?.state.isActive == true
            HStack(spacing: 10) {
                Button {
                    performPrimaryAction(action, for: entry)
                } label: {
                    HStack(spacing: 6) {
                        if actionActive {
                            ProgressView().controlSize(.small)
                        } else {
                            Image(systemName: primaryActionSymbol(action))
                        }
                        Text(actionActive ? (progress?.summaryText ?? "Setting up...") : action.title)
                    }
                }
                .buttonStyle(PrimaryActionButtonStyle())
                .disabled(actionActive || primaryActionDisabled(action, for: entry))
                .help(primaryActionHelp(action, for: entry))

                Button {
                    // Opening Advanced Tuning targets this model for editing only; it never
                    // changes the app's active model selection.
                    appState.tuningModelId = entry.id
                    showNarrowInspector = false
                    appState.selectedSection = .optimize
                } label: {
                    Label("Advanced Tuning", systemImage: "slider.horizontal.3")
                }
                .buttonStyle(.bordered)
                .help("Open tuning settings for \(entry.name) without changing the active model.")

                if let path = entry.path {
                    Button("Reveal in Finder") {
                        appState.revealInFinder(path)
                    }
                    .buttonStyle(.bordered)
                }
            }

            // Capability pills (honest status preserved from engine registry)
            if let caps = entry.capabilities, !caps.isEmpty {
                capabilityPillsRow(caps)
            }

            // Live preflight check panel (strictly this model's report)
            if let pf = appState.setupPreflight(for: entry.id) {
                preflightPanel(pf, entry: entry, isServing: isServing)
            }

            // Staged activation & harness sync result card (strictly this model's result)
            if let res = appState.setupOnboardResult(for: entry.id) {
                onboardResultPanel(res, entry: entry, isServing: isServing)
            }

            if let progress = progress, !progress.state.isActive,
               progress.state.isTerminalProblem || progress.state == .cancelled,
               let error = progress.errorMessage, !error.isEmpty,
               appState.setupOnboardResult(for: entry.id) == nil {
                SurfacePanel(padding: 12) {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(HarnessPalette.statusDanger)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(progress.state == .blocked ? "Blocked by memory check" : "Setup needs attention")
                                .font(.callout.weight(.semibold))
                            Text(error)
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .textSelection(.enabled)
                        }
                        Spacer()
                        Button("Retry") {
                            Task { _ = await appState.retryModelSetup(entry) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(appState.hasConflictingForUI)
                        if progress.state == .blocked && appState.canForceActivate(entry.id) {
                            Button("Force This Model") {
                                Task { _ = await appState.retryModelSetup(entry, force: true) }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(appState.hasConflictingForUI)
                        }
                    }
                }
            }

            // Built-in local-only Test Model
            testModelPanel(entry)

            if let serveErr = appState.modelServeErrors[entry.id], !serveErr.isEmpty {
                SurfacePanel(padding: 12) {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(HarnessPalette.statusDanger)
                        Text(serveErr)
                            .font(.callout)
                            .foregroundStyle(HarnessPalette.inkPrimary)
                            .textSelection(.enabled)
                        Spacer()
                        Button("Copy error") {
                            copyToClipboard(serveErr)
                            appState.showToast("Copied error details.", isError: false)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                    }
                }
            }

            // Memory fit bar
            SurfacePanel(padding: 14) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Apple Silicon memory fit")
                            .font(.headline)
                        Spacer()
                        fitPill(entry.fit, label: entry.fitLabel)
                    }
                    let size = entry.sizeGb ?? 0
                    let ratio = min(1.0, (wiredGb ?? 0) > 0 ? (size * 1.2) / (wiredGb ?? 1) : 0)
                    GeometryReader { barGeo in
                        ZStack(alignment: .leading) {
                            RoundedRectangle(cornerRadius: 4)
                                .fill(HarnessPalette.surfaceSubtle)
                            RoundedRectangle(cornerRadius: 4)
                                .fill(
                                    entry.fit == "too_large"
                                        ? HarnessPalette.statusDanger
                                        : (entry.fit == "tight" ? HarnessPalette.statusWarning : HarnessPalette.statusVerified)
                                )
                                .frame(width: max(size > 0 && wiredGb != nil ? 8 : 0, barGeo.size.width * ratio))
                        }
                    }
                    .frame(height: 8)
                    Text(
                        entry.sizeGb != nil
                            ? "Weights \(MetricFormatting.gigabytes(entry.sizeGb))\(entry.sizeTruncated == true ? " (partial scan)" : "") (est. \(String(format: "%.1f GB", (entry.sizeGb ?? 0) * 1.2)) with KV/runtime) against \(wiredGb.map { "\(Int($0)) GB wired GPU ceiling" } ?? "unmeasured GPU ceiling")."
                            : "Disk size unmeasured (served remotely on loopback)."
                    )
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    if appState.needsWiredLimitBoost {
                        let currentMb = appState.dashboard?.hardwareRuntime.hardware.wiredLimitMb ?? 0
                        HStack(spacing: 8) {
                            Text("macOS default Metal GPU cap is active (iogpu.wired_limit_mb=\(currentMb)).")
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.statusWarning)
                            Spacer()
                            Button {
                                Task { _ = await appState.applyMetalWiredLimit(interactive: true) }
                            } label: {
                                if appState.isApplyingWiredLimit {
                                    HStack(spacing: 4) {
                                        ProgressView().controlSize(.small)
                                        Text("Raising...")
                                    }
                                } else {
                                    Text("Raise GPU Limit...")
                                }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(appState.isApplyingWiredLimit)
                        }
                        .padding(.top, 2)
                    }
                }
            }

            SurfacePanel(padding: 14) {
                VStack(alignment: .leading, spacing: 8) {
                    fact("Model ID", entry.id)
                    fact("Format", entry.format + (entry.quantization.map { " (\($0))" } ?? ""))
                    fact("Size", MetricFormatting.gigabytes(entry.sizeGb))
                    if let url = entry.baseUrl {
                        fact("Loopback URL", url)
                    }
                    if let path = entry.path {
                        fact("Path", path)
                    }
                }
            }
        }
    }

    // MARK: - Context actions, Test Model & persistent progress cards

    private func localEntry(for modelId: String) -> LocalModelEntry? {
        let key = ModelSetupIdentity.normalizeModelId(modelId)
        return appState.localModels.first { ModelSetupIdentity.normalizeModelId($0.id) == key }
    }

    private func primaryActionSymbol(_ action: ModelPrimaryAction) -> String {
        switch action {
        case .downloadAndOptimize, .optimizeAndAdd: return "wand.and.stars"
        case .viewQueue: return "clock"
        case .activate, .retrySetup, .retrySync: return "bolt.circle.fill"
        case .testModel: return "checkmark.bubble"
        case .viewCompatibility: return "info.circle"
        }
    }

    private func primaryActionHelp(_ action: ModelPrimaryAction, for entry: LocalModelEntry) -> String {
        if entry.path == nil && !entry.live {
            return "No local weight directory recorded for this model."
        }
        switch action {
        case .downloadAndOptimize, .optimizeAndAdd:
            return "Run memory preflight, optimize, load, verify capabilities and sync connected harnesses."
        case .viewQueue:
            return "This model already has setup work in progress or waiting."
        case .activate, .retrySetup:
            return "Continue setup for this model using the shared download/import pipeline."
        case .testModel:
            return "Send a prompt to the active local model only."
        case .retrySync:
            return "Retry harness synchronization without re-optimizing the model."
        case .viewCompatibility:
            return "This model is not compatible with the intended workload."
        }
    }

    private func primaryActionDisabled(_ action: ModelPrimaryAction, for entry: LocalModelEntry) -> Bool {
        if appState.hasConflictingForUI { return true }
        switch action {
        case .viewQueue, .viewCompatibility, .downloadAndOptimize:
            return true
        case .testModel:
            return testDisabledReason(for: entry) != nil
        case .optimizeAndAdd, .activate, .retrySetup, .retrySync:
            return (entry.path == nil && !entry.live) || isDownloading(entry)
        }
    }

    private func performPrimaryAction(_ action: ModelPrimaryAction, for entry: LocalModelEntry) {
        switch action {
        case .optimizeAndAdd, .activate:
            Task { _ = await appState.onboardAndSyncModel(entry) }
        case .retrySetup:
            Task { _ = await appState.retryModelSetup(entry) }
        case .retrySync:
            Task { _ = await appState.retryModelSync(entry) }
        case .testModel:
            Task { _ = await appState.runModelTest() }
        case .viewQueue, .viewCompatibility, .downloadAndOptimize:
            break
        }
    }

    private func testDisabledReason(for entry: LocalModelEntry) -> String? {
        guard let endpoint = appState.activeEndpoint else {
            return "No active model endpoint is available."
        }
        guard ModelSetupIdentity.normalizeModelId(endpoint.modelId) == ModelSetupIdentity.normalizeModelId(entry.id) else {
            return "Activate this local model to test it."
        }
        guard entry.runtimeState == "running" || entry.live else {
            return "The engine has not reported this model as running."
        }
        if let reason = ModelTestEndpointGuard.rejectionReason(for: endpoint) {
            return reason
        }
        if appState.isRuntimeBusy {
            return "Wait for the current setup or configuration operation to finish."
        }
        return nil
    }

    private func testModelPanel(_ entry: LocalModelEntry) -> some View {
        let reason = testDisabledReason(for: entry)
        let inFlight = appState.isModelTestInFlight(entry.id)
        let result = appState.modelTestResult(for: entry.id)
        return SurfacePanel(padding: 12) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("Test Model")
                        .font(.callout.weight(.semibold))
                    StatusPill(label: "Local only", tone: .neutral, showDot: false)
                    Spacer()
                    if inFlight {
                        ProgressView().controlSize(.small)
                    }
                }
                TextField("Prompt", text: Binding(
                    get: { appState.modelTestPrompt },
                    set: { appState.modelTestPrompt = $0 }
                ))
                .textFieldStyle(.roundedBorder)
                HStack(spacing: 8) {
                    Button(inFlight ? "Testing..." : "Test Model") {
                        Task { _ = await appState.runModelTest() }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(inFlight || reason != nil)
                    Text(reason ?? "Runs only the active local model through its loopback endpoint; never falls back to cloud.")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .lineLimit(2)
                }
                if let result {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 6) {
                            StatusPill(label: result.ok ? "Passed" : "Failed", tone: result.ok ? .verified : .danger, showDot: false)
                            if let latency = result.latencyMs {
                                Text(MetricFormatting.latencyMs(latency))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                            if let tps = result.tokensPerSecond {
                                Text(String(format: "%.1f tok/s", tps))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                            if let tokens = result.completionTokens {
                                Text("\(tokens) tokens")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                        }
                        if let reply = result.reply, !reply.isEmpty {
                            Text(reply)
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.inkPrimary)
                                .textSelection(.enabled)
                        }
                        if let error = result.error, !error.isEmpty {
                            Text(error)
                                .font(.caption)
                                .foregroundStyle(HarnessPalette.statusDanger)
                                .textSelection(.enabled)
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var setupProgressSection: some View {
        let all = Array(appState.setupProgressByModelId.values)
        let active = all.filter { $0.state.isActive }.sorted { $0.createdAt < $1.createdAt }
        let problems = all
            .filter { $0.state.isTerminalProblem || $0.state == .cancelled }
            .sorted { $0.updatedAt > $1.updatedAt }
        let latestReady = all
            .filter { $0.state == .ready }
            .sorted { $0.updatedAt > $1.updatedAt }
            .prefix(1)
        let ordered = active + problems + Array(latestReady)
        if !ordered.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Text("Model setup")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    if appState.setupQueue.count > 0 {
                        Text("\(appState.setupQueue.count) queued")
                            .font(.caption2)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    Spacer()
                }
                ForEach(ordered) { progress in
                    setupProgressCard(progress)
                }
            }
        }
    }

    private func progressTone(_ state: ModelSetupProgressState) -> StatusPill.Tone {
        switch state {
        case .queued: return .warning
        case .running: return .accent
        case .ready: return .verified
        case .needsAttention, .blocked, .failed: return state == .failed || state == .blocked ? .danger : .warning
        case .cancelled: return .neutral
        }
    }

    private func progressStateLabel(_ state: ModelSetupProgressState) -> String {
        switch state {
        case .queued: return "Queued"
        case .running: return "Optimizing"
        case .ready: return "Ready"
        case .needsAttention: return "Needs Attention"
        case .blocked: return "Blocked"
        case .failed: return "Failed"
        case .cancelled: return "Cancelled"
        }
    }

    private func stageSymbol(_ state: ModelSetupStageState) -> (symbol: String, color: Color) {
        switch state {
        case .pending: return ("circle", HarnessPalette.inkSecondary)
        case .inProgress: return ("circle.dotted", HarnessPalette.accentBlue)
        case .completed: return ("checkmark.circle.fill", HarnessPalette.statusVerified)
        case .failed, .blocked: return ("xmark.octagon.fill", HarnessPalette.statusDanger)
        case .skipped: return ("minus.circle", HarnessPalette.inkSecondary)
        }
    }

    private func setupProgressCard(_ progress: ModelSetupProgress) -> some View {
        let entry = localEntry(for: progress.modelId)
        let detailsExpanded = Binding<Bool>(
            get: { expandedProgressDetails.contains(progress.id) },
            set: { value in
                if value { expandedProgressDetails.insert(progress.id) }
                else { expandedProgressDetails.remove(progress.id) }
            }
        )
        return SurfacePanel(padding: 12) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text(progress.title)
                        .font(.callout.weight(.semibold))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    StatusPill(label: progressStateLabel(progress.state), tone: progressTone(progress.state), showDot: false)
                    Spacer()
                    if progress.source == .download {
                        StatusPill(label: "Download", tone: .neutral, showDot: false)
                    } else if progress.source == .imported {
                        StatusPill(label: "Import", tone: .neutral, showDot: false)
                    }
                }
                Text(progress.summaryText)
                    .font(.caption)
                    .foregroundStyle(progress.state.isTerminalProblem ? HarnessPalette.statusDanger : HarnessPalette.inkSecondary)
                VStack(alignment: .leading, spacing: 5) {
                    ForEach(progress.stages) { stage in
                        HStack(alignment: .top, spacing: 8) {
                            if stage.state == .inProgress {
                                ProgressView().controlSize(.mini).frame(width: 14)
                            } else {
                                let visual = stageSymbol(stage.state)
                                Image(systemName: visual.symbol)
                                    .font(.caption)
                                    .foregroundStyle(visual.color)
                                    .frame(width: 14)
                            }
                            VStack(alignment: .leading, spacing: 1) {
                                Text(stage.kind.title)
                                    .font(.caption.weight(stage.state == .inProgress ? .semibold : .regular))
                                    .foregroundStyle(stage.state == .pending || stage.state == .skipped ? HarnessPalette.inkSecondary : HarnessPalette.inkPrimary)
                                if let detail = stage.detail, !detail.isEmpty {
                                    Text(detail)
                                        .font(.caption2)
                                        .foregroundStyle(stage.state == .failed || stage.state == .blocked ? HarnessPalette.statusDanger : HarnessPalette.inkSecondary)
                                        .textSelection(.enabled)
                                }
                            }
                            Spacer()
                        }
                    }
                }
                if let error = progress.errorMessage, !error.isEmpty {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.statusDanger)
                        .textSelection(.enabled)
                }
                HStack(spacing: 8) {
                    if progress.state.isActive, progress.canCancel {
                        Button("Cancel") {
                            appState.cancelModelSetup(progress.modelId)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    } else if progress.state.isTerminalProblem || progress.state == .cancelled {
                        if let entry {
                            if progress.state == .needsAttention {
                                Button("Retry Sync") {
                                    Task { _ = await appState.retryModelSync(entry) }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .disabled(appState.hasConflictingForUI)
                            } else {
                                Button("Retry Setup") {
                                    Task { _ = await appState.retryModelSetup(entry) }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .disabled(appState.hasConflictingForUI)
                            }
                            if progress.state == .blocked && appState.canForceActivate(progress.modelId) {
                                Button("Force This Model") {
                                    Task { _ = await appState.retryModelSetup(entry, force: true) }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                .disabled(appState.hasConflictingForUI)
                                .help("Overrides the memory preflight only for \(progress.modelName).")
                            }
                        } else if progress.source == .download {
                            Button("Retry Download") {
                                Task { await appState.startHFDownload(repoId: progress.modelId) }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                        Button("Dismiss") {
                            appState.dismissModelSetupResult(for: progress.modelId)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    } else if progress.state == .ready {
                        Button("Dismiss") {
                            appState.dismissModelSetupResult(for: progress.modelId)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    if let tail = progress.logTail, !tail.isEmpty {
                        Button(detailsExpanded.wrappedValue ? "Hide Details" : "View Details") {
                            detailsExpanded.wrappedValue.toggle()
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    Spacer()
                }
                if detailsExpanded.wrappedValue, let tail = progress.logTail, !tail.isEmpty {
                    Text(tail)
                        .font(.caption2.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                        .background(RoundedRectangle(cornerRadius: 6).fill(HarnessPalette.canvas))
                }
            }
        }
    }

    // MARK: - Storage sheet (non-destructive)

    private var storageSheet: some View {
        let summary = appState.storageSummary
        return VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Storage management")
                        .font(.headline)
                    Text("Hide models from the library view and reveal them again later. Nothing is deleted from disk.")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
                Button("Close") {
                    showStorageSheet = false
                }
                .keyboardShortcut(.cancelAction)
            }
            .padding(16)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    SurfacePanel(padding: 12) {
                        HStack(spacing: 20) {
                            storageStat("Visible", "\(summary.visibleCount)", MetricFormatting.gigabytes(summary.visibleSizeGb))
                            storageStat("Hidden", "\(summary.hiddenCount)", MetricFormatting.gigabytes(summary.hiddenSizeGb))
                            storageStat("On disk total", "\(appState.localModels.count)", MetricFormatting.gigabytes(summary.totalSizeGb))
                            if summary.unmeasuredCount > 0 {
                                storageStat("Unmeasured", "\(summary.unmeasuredCount)", "size unknown")
                            }
                            Spacer()
                        }
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Downloaded models and local assets")
                            .font(.callout.weight(.semibold))
                        ForEach(appState.localModels) { entry in
                            let hidden = isModelHidden(entry)
                            HStack(spacing: 10) {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Text(entry.name)
                                            .font(.callout.weight(.medium))
                                            .lineLimit(1)
                                            .truncationMode(.middle)
                                        if hidden {
                                            StatusPill(label: "Hidden", tone: .neutral, showDot: false)
                                        }
                                    }
                                    Text("\(entry.id) · \(MetricFormatting.gigabytes(entry.sizeGb))")
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                }
                                Spacer()
                                Button(hidden ? "Reveal" : "Hide") {
                                    if hidden { appState.revealModelInLibrary(entry) }
                                    else { appState.hideModelFromLibrary(entry) }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                                if let path = entry.path {
                                    Button("Reveal in Finder") {
                                        appState.revealInFinder(path)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                }
                            }
                            .padding(.vertical, 4)
                            Divider()
                        }
                    }
                    SurfacePanel(padding: 12) {
                        Text("Non-destructive by design: hiding removes the item only from the visible library using local app state. It never moves or deletes model files, caches, or cached profiles.")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                }
                .padding(16)
            }
        }
        .frame(minWidth: 540, idealWidth: 620, minHeight: 440)
    }

    private func isModelHidden(_ entry: LocalModelEntry) -> Bool {
        appState.hiddenModelIds.contains(ModelSetupIdentity.normalizeModelId(entry.id))
    }

    private func storageStat(_ label: String, _ count: String, _ size: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(HarnessPalette.inkSecondary)
            Text(count)
                .font(.callout.monospacedDigit().weight(.semibold))
            Text(size)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(HarnessPalette.inkSecondary)
        }
    }

    // MARK: - Hugging Face Hub Browser & Downloads

    private func huggingFaceView(state: AppState, narrow: Bool) -> some View {
        @Bindable var bindable = state
        return ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                // Search & quick filter chips
                HStack(spacing: 8) {
                    TextField("Search Hugging Face Hub (e.g. Qwen3-Coder MLX 4bit)", text: $bindable.hfSearchQuery)
                        .textFieldStyle(.roundedBorder)
                        .onSubmit {
                            Task { await appState.searchHuggingFace() }
                        }
                    Button(appState.hfSearching ? "Searching..." : "Search") {
                        Task { await appState.searchHuggingFace() }
                    }
                    .buttonStyle(PrimaryActionButtonStyle(compact: true))
                    .disabled(appState.hfSearching)
                }

                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach([("mlx", "MLX 4-bit"), ("coding", "Coding"), ("gguf", "GGUF"), ("helper", "Fast Helpers ≤4B")], id: \.0) { key, label in
                            let selected = appState.hfCategory == key
                            Button(label) {
                                Task { await appState.searchHuggingFace(category: key) }
                            }
                            .buttonStyle(SelectionChipStyle(selected: selected))
                        }
                    }
                }

                // Direct repo ID download fallback
                if !appState.hfCliAvailable {
                    SurfacePanel(padding: 12) {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                Image(systemName: "wrench.and.screwdriver")
                                    .foregroundStyle(HarnessPalette.statusWarning)
                                Text("Hugging Face CLI not found on PATH.")
                                    .font(.callout.weight(.medium))
                                    .foregroundStyle(HarnessPalette.inkPrimary)
                            }
                            HStack(spacing: 8) {
                                Text("pip install huggingface_hub")
                                    .font(.caption.monospaced())
                                    .foregroundStyle(HarnessPalette.inkPrimary)
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 4)
                                    .background(
                                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                                            .fill(HarnessPalette.surfaceSubtle)
                                    )
                                    .textSelection(.enabled)
                                Button("Copy command") {
                                    copyToClipboard("pip install huggingface_hub")
                                    appState.showToast("Copied install command.", isError: false)
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.mini)
                            }
                        }
                    }
                }

                HStack(spacing: 8) {
                    TextField("Or download exact repo ID (owner/model)", text: $manualRepoId)
                        .textFieldStyle(.roundedBorder)
                    Button("Download") {
                        let repo = manualRepoId.trimmingCharacters(in: .whitespacesAndNewlines)
                        Task {
                            await appState.startHFDownload(repoId: repo)
                            manualRepoId = ""
                        }
                    }
                    .buttonStyle(.bordered)
                    .disabled(!manualRepoId.contains("/") || !appState.hfCliAvailable)
                }

                VStack(alignment: .leading, spacing: 4) {
                    Toggle("Keep Mac awake during downloads (caffeinate)", isOn: $bindable.keepAwakeDuringDownloads)
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Toggle("Auto-optimize & add to harnesses when engine is idle", isOn: $bindable.autoOptimizeAfterDownload)
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }

                // Active Downloads tray
                if !appState.hfDownloads.isEmpty {
                    SurfacePanel(padding: 12) {
                        VStack(alignment: .leading, spacing: 10) {
                            Text("Downloads (\(appState.hfDownloads.count))")
                                .font(.headline)
                            ForEach(Array(appState.hfDownloads.enumerated()), id: \.element.id) { idx, job in
                                downloadProgressRow(job, compact: false)
                                if idx < appState.hfDownloads.count - 1 {
                                    Divider()
                                }
                            }
                        }
                    }
                }

                if let err = appState.hfOfflineError {
                    SurfacePanel(padding: 12) {
                        HStack(spacing: 8) {
                            Image(systemName: "wifi.slash")
                                .foregroundStyle(HarnessPalette.statusWarning)
                            Text(err)
                                .font(.callout)
                                .foregroundStyle(HarnessPalette.inkPrimary)
                        }
                    }
                }

                if appState.hfResults.isEmpty && !appState.hfSearching && appState.hfOfflineError == nil {
                    SurfacePanel(padding: 16) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Search Hugging Face Hub for Apple Silicon-compatible models.")
                                .foregroundStyle(HarnessPalette.inkSecondary)
                            Button("Search MLX 4-bit") {
                                Task { await appState.searchHuggingFace(category: "mlx") }
                            }
                            .buttonStyle(PrimaryActionButtonStyle(compact: true))
                        }
                    }
                } else {
                    SurfacePanel(padding: 0) {
                        VStack(spacing: 0) {
                            ForEach(Array(appState.hfResults.enumerated()), id: \.element.id) { idx, item in
                                let alreadyLocal = ModelSetupIdentity.isRepoInLibrary(item.repoId, models: appState.localModels)
                                let isDownloading = appState.hfDownloads.contains {
                                    ModelSetupIdentity.normalizeRepoId($0.repoId) == ModelSetupIdentity.normalizeRepoId(item.repoId) && $0.status == "downloading"
                                }
                                let tooLarge = item.fit == "too_large"
                                HStack(spacing: 10) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        HStack(spacing: 6) {
                                            Text(item.repoId)
                                                .font(.callout.monospaced().weight(.medium))
                                                .foregroundStyle(HarnessPalette.inkPrimary)
                                                .lineLimit(1)
                                            if alreadyLocal {
                                                StatusPill(label: "In library", tone: .verified, showDot: false)
                                            }
                                        }
                                        HStack(spacing: 8) {
                                            Text("\(item.format)" + (item.quantization.map { " \($0)" } ?? ""))
                                                .font(.caption2)
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                            Text("\(MetricFormatting.compactDownloads(item.downloads)) downloads")
                                                .font(.caption2.monospacedDigit())
                                                .foregroundStyle(HarnessPalette.inkSecondary)
                                            if let est = item.estimatedSizeGb {
                                                Text("~\(String(format: "%.1f GB", est)) est.")
                                                    .font(.caption2.monospacedDigit())
                                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                            }
                                        }
                                    }
                                    Spacer()
                                    fitPill(item.fit, label: item.fit == "comfortable" ? "Fits" : item.fitLabel)
                                    Button(HFDownloadActionLabel.title(isDownloading: isDownloading, alreadyLocal: alreadyLocal, autoOptimize: appState.autoOptimizeAfterDownload)) {
                                        Task { await appState.startHFDownload(repoId: item.repoId) }
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .disabled(tooLarge || isDownloading || !appState.hfCliAvailable)
                                    .help(tooLarge ? "Estimated weights + KV exceed this Mac's wired GPU memory budget." : (!appState.hfCliAvailable ? "Install huggingface_hub (`hf` CLI) to download models." : ""))
                                }
                                .padding(.horizontal, 14)
                                .padding(.vertical, 10)
                                if idx < appState.hfResults.count - 1 {
                                    Divider().padding(.leading, 14)
                                }
                            }
                        }
                    }
                }
            }
            .padding(narrow ? 12 : 22)
        }
        .task {
            if appState.hfResults.isEmpty && !appState.hfSearching {
                await appState.searchHuggingFace()
            }
        }
    }

    private func capabilityPillsRow(_ caps: [String: JSONValue]) -> some View {
        let keys = caps.keys.sorted()
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(keys, id: \.self) { key in
                    let val = caps[key]
                    let (label, tone) = formatCapabilityPill(key: key, value: val)
                    StatusPill(label: label, tone: tone, showDot: false)
                }
            }
        }
    }

    private func formatCapabilityPill(key: String, value: JSONValue?) -> (String, StatusPill.Tone) {
        let name = key.replacingOccurrences(of: "_", with: " ").capitalized
        if let b = value?.boolValue {
            return ("\(name): \(b ? "Verified" : "Unsupported")", b ? .verified : .neutral)
        }
        if let s = value?.stringValue {
            let lower = s.lowercased()
            if lower == "verified" || lower == "ok" || lower == "passed" {
                return ("\(name): Verified", .verified)
            } else if lower == "unsupported" || lower == "not_supported" {
                return ("\(name): Unsupported", .neutral)
            } else if lower.hasPrefix("skipped") {
                return ("\(name): Skipped", .neutral)
            } else if lower == "failed" || lower == "error" {
                return ("\(name): Failed", .danger)
            }
            return ("\(name): \(s)", .neutral)
        }
        if let obj = value?.objectValue {
            let statusStr = obj["status"]?.stringValue?.lowercased()
            if let s = statusStr {
                return formatCapabilityPill(key: key, value: .string(s))
            }
            if let ok = obj["ok"]?.boolValue {
                return ("\(name): \(ok ? "Verified" : "Unverified")", ok ? .verified : .warning)
            }
            if let passed = obj["passed"]?.boolValue {
                return ("\(name): \(passed ? "Verified" : "Failed")", passed ? .verified : .danger)
            }
        }
        if let n = value?.intValue {
            return ("\(name): \(n)", .neutral)
        }
        return ("\(name): Unverified", .neutral)
    }

    private func preflightPanel(_ pf: PreflightReport, entry: LocalModelEntry, isServing: Bool) -> some View {
        let tone: StatusPill.Tone = pf.status == "block" ? .danger : (pf.status == "warn" ? .warning : .verified)
        let title: String = pf.status == "block" ? "Preflight Blocked" : (pf.status == "warn" ? "Preflight Warning" : "Preflight Ready")
        let showForce = appState.canForceActivate(entry.id)
        return SurfacePanel(padding: 12) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Live memory preflight")
                        .font(.callout.weight(.semibold))
                    StatusPill(label: title, tone: tone, showDot: false)
                    Spacer()
                    if showForce {
                        Button("Activate Anyway (Force)") {
                            Task { _ = await appState.onboardAndSyncModel(entry, force: true) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(isServing)
                    }
                }
                HStack(spacing: 14) {
                    if let avail = pf.estimatedAvailableGb {
                        Text("Est. available: \(MetricFormatting.gigabytes(avail))")
                            .font(.caption.monospacedDigit())
                    }
                    if let need = pf.neededGb {
                        Text("Needed: \(MetricFormatting.gigabytes(need))")
                            .font(.caption.monospacedDigit())
                    }
                    if let credit = pf.ojasrunUnloadableGb, credit > 0 {
                        Text("Includes \(MetricFormatting.gigabytes(credit)) unloadable OjasRun model")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                }
                if let portErr = pf.portConflict, !portErr.isEmpty {
                    Text("Port conflict: \(portErr)")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.statusDanger)
                }
                if let warnings = pf.warnings, !warnings.isEmpty {
                    ForEach(warnings, id: \.self) { w in
                        Text("• \(w)")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.statusWarning)
                    }
                }
                if let runtimes = pf.competingRuntimes, !runtimes.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Other runtimes using memory (stop manually if needed):")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(HarnessPalette.inkSecondary)
                        ForEach(runtimes) { rt in
                            let portsText = (rt.ports ?? []).isEmpty ? "" : " · ports \((rt.ports ?? []).map(String.init).joined(separator: ", "))"
                            Text("\(rt.name) (\(rt.ownerApp)) · \(MetricFormatting.gigabytes(rt.memoryGb))\(portsText)")
                                .font(.caption2.monospaced())
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        }
                    }
                }
            }
        }
    }

    private func onboardResultPanel(_ res: OnboardSyncResponse, entry: LocalModelEntry, isServing: Bool) -> some View {
        let engineOk = res.engineActivated == true || (res.engineActivated == nil && res.ok)
        let syncSummary = ModelSetupSyncSummary(report: res.harnessSync)
        let hasSyncIssues = syncSummary.failedCount > 0
        let badgeLabel: String = {
            if !engineOk { return res.blockedByPreflight == true ? "Blocked" : "Failed" }
            if syncSummary.isFullSuccess { return "Activated & Synced" }
            if syncSummary.failedCount > 0 && syncSummary.syncedCount == 0 { return "Engine OK · Sync Failed" }
            if syncSummary.failedCount > 0 { return "Engine OK · Sync Issues" }
            if syncSummary.syncedCount > 0 && syncSummary.skippedCount > 0 { return "Engine OK · Some Skipped" }
            return "Engine OK · No Harnesses Synced"
        }()
        let badgeTone: StatusPill.Tone = {
            if !engineOk { return .danger }
            if syncSummary.isFullSuccess { return .verified }
            if hasSyncIssues { return .danger }
            return .warning
        }()
        return SurfacePanel(padding: 12) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("Last activation result")
                        .font(.callout.weight(.semibold))
                    StatusPill(label: badgeLabel, tone: badgeTone)
                    Spacer()
                    if engineOk && syncSummary.needsAttention {
                        Button("Retry Harness Sync") {
                            Task { _ = await appState.retryModelSync(entry) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                        .disabled(appState.hasConflictingForUI)
                    }
                    if res.blockedByPreflight == true && appState.canForceActivate(entry.id) {
                        Button("Activate Anyway (Force)") {
                            Task { _ = await appState.onboardAndSyncModel(entry, force: true) }
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.mini)
                        .disabled(isServing || appState.hasConflictingForUI)
                    }
                    Button {
                        appState.dismissModelSetupResult(for: entry.id)
                    } label: {
                        Image(systemName: "xmark")
                            .font(.caption2)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Dismiss activation result")
                }
                if engineOk && syncSummary.needsAttention {
                    Text(syncSummary.detailText)
                        .font(.caption)
                        .foregroundStyle(hasSyncIssues ? HarnessPalette.statusDanger : HarnessPalette.statusWarning)
                }

                // Engine stage
                HStack(spacing: 6) {
                    Text("Engine:")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    if engineOk {
                        Text("Activated & verified in OjasRun")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.statusVerified)
                    } else if let recovery = res.recoveryState, !recovery.isEmpty {
                        Text("Not activated (\(recovery))")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.statusDanger)
                    } else {
                        Text(res.error ?? "Not activated")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.statusDanger)
                    }
                }
                if let err = res.error, !err.isEmpty, !engineOk {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkPrimary)
                        .textSelection(.enabled)
                }
                if let tail = res.logTail, !tail.isEmpty {
                    DisclosureGroup("Startup log tail", isExpanded: $showOnboardLogTail) {
                        Text(tail)
                            .font(.caption2.monospaced())
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(8)
                            .background(RoundedRectangle(cornerRadius: 6).fill(HarnessPalette.canvas))
                    }
                    .font(.caption)
                }

                // Capabilities stage
                if let caps = res.capabilities, !caps.isEmpty {
                    capabilityPillsRow(caps)
                }

                // Harness sync stage
                if let results = res.harnessSync?.results, !results.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("Harness sync")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(HarnessPalette.inkSecondary)
                        ForEach(results) { item in
                            HStack(spacing: 6) {
                                StatusPill(
                                    label: item.ok ? "Synced" : (item.skipped ? "Skipped" : "Failed"),
                                    tone: item.ok ? .verified : (item.skipped ? .neutral : .danger),
                                    showDot: false
                                )
                                Text(item.id)
                                    .font(.caption.weight(.medium))
                                Text(item.message)
                                    .font(.caption2)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                    .lineLimit(2)
                            }
                        }
                    }
                }
            }
        }
    }

    private func fitPill(_ fit: String, label: String) -> some View {
        switch fit {
        case "comfortable": return StatusPill(label: label, tone: .verified, showDot: false)
        case "tight": return StatusPill(label: label, tone: .warning, showDot: false)
        case "too_large": return StatusPill(label: label, tone: .danger, showDot: false)
        default: return StatusPill(label: label, tone: .neutral, showDot: false)
        }
    }

    private func fact(_ label: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(label)
                .font(.caption)
                .foregroundStyle(HarnessPalette.inkSecondary)
                .frame(width: 110, alignment: .leading)
            Text(value)
                .font(.callout.monospaced())
                .foregroundStyle(HarnessPalette.inkPrimary)
                .textSelection(.enabled)
            Spacer()
        }
    }
}
