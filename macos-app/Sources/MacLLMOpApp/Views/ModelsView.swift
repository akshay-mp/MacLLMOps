import MacLLMOpCore
import SwiftUI

struct ModelsView: View {
    @Environment(AppState.self) private var appState
    @State private var manualRepoId = ""
    @State private var showNarrowInspector = false

    private var selectedLocal: LocalModelEntry? {
        appState.localModels.first { $0.id == appState.selectedModelEntryId } ?? appState.localModels.first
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
                            Button("Add Folder...") {
                                Task { await appState.addLocalModelFolder() }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                        if appState.localModels.isEmpty {
                            localEmptyState
                        } else {
                            ForEach(appState.localModels) { entry in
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
                    .padding(12)
                }
            } else {
                HStack(spacing: 0) {
                    VStack(spacing: 0) {
                        HStack {
                            Text("On this Mac")
                                .font(.headline)
                            Spacer()
                            Button("Add Folder...") {
                                Task { await appState.addLocalModelFolder() }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                        }
                        .padding(12)
                        Divider()
                        List(selection: Binding(
                            get: { appState.selectedModelEntryId },
                            set: { appState.selectedModelEntryId = $0 }
                        )) {
                            ForEach(appState.localModels) { entry in
                                localModelRow(entry)
                                    .tag(entry.id)
                                    .listRowInsets(EdgeInsets(top: 6, leading: 10, bottom: 6, trailing: 10))
                            }
                        }
                        .listStyle(.inset)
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
                    Button("Add Folder...") {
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
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(entry.name)
                        .font(.callout.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if entry.isActive {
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
            }
            Spacer()
            if entry.live {
                StatusPill(label: "Live", tone: .verified)
            } else {
                fitPill(entry.fit, label: entry.fit == "comfortable" ? "Fits" : entry.fitLabel)
            }
        }
        .padding(.vertical, 2)
    }

    private func localInspector(_ entry: LocalModelEntry) -> some View {
        let wiredGb = appState.dashboard?.hardwareRuntime.hardware.wiredLimitMb.flatMap { $0 > 0 ? Double($0) / 1024.0 : nil }
        return VStack(alignment: .leading, spacing: 18) {
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(entry.name)
                            .font(.title3.weight(.semibold))
                            .textSelection(.enabled)
                        if entry.live {
                            StatusPill(label: "Served Live", tone: .verified)
                        }
                        if entry.isActive {
                            StatusPill(label: "Active", tone: .accent)
                        }
                    }
                    Text("Source: \(entry.source.replacingOccurrences(of: "_", with: " "))")
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
            }

            // Action buttons
            let isServing = appState.servingModelIds.contains(entry.id)
            HStack(spacing: 10) {
                if entry.live {
                    Button {
                        Task {
                            if await appState.selectModel(entry) {
                                showNarrowInspector = false
                                appState.selectedSection = .optimize
                            }
                        }
                    } label: {
                        Label("Optimize This Model", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(PrimaryActionButtonStyle())
                } else {
                    Button {
                        Task { await appState.serveModel(entry) }
                    } label: {
                        HStack(spacing: 6) {
                            if isServing {
                                ProgressView().controlSize(.small)
                            } else {
                                Image(systemName: "play.circle.fill")
                            }
                            Text(isServing ? "Loading..." : "Load into OjasRun")
                        }
                    }
                    .buttonStyle(PrimaryActionButtonStyle())
                    .disabled(isServing || entry.path == nil)
                    .help(entry.path == nil ? "No local weight directory recorded for this model." : "Onboard and start serving this model in OjasRun so it can be benchmarked live.")

                    Button {
                        Task {
                            if await appState.selectModel(entry) {
                                showNarrowInspector = false
                                appState.selectedSection = .optimize
                            }
                        }
                    } label: {
                        Label("Optimize This Model", systemImage: "wand.and.stars")
                    }
                    .buttonStyle(.bordered)
                    .disabled(true)
                    .help("Load this model into OjasRun first so optimization can benchmark it live.")
                }

                if !entry.isActive {
                    Button("Set Active") {
                        Task { await appState.selectModel(entry) }
                    }
                    .buttonStyle(.bordered)
                }

                if let path = entry.path {
                    Button("Reveal in Finder") {
                        appState.revealInFinder(path)
                    }
                    .buttonStyle(.bordered)
                }
            }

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

                Toggle("Keep Mac awake during downloads (caffeinate)", isOn: $bindable.keepAwakeDuringDownloads)
                    .toggleStyle(.checkbox)
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)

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
                                let alreadyLocal = appState.localModels.contains {
                                    $0.id.lowercased() == item.repoId.lowercased()
                                        || $0.name.lowercased() == item.repoId.split(separator: "/").last.map { String($0).lowercased() }
                                }
                                let isDownloading = appState.hfDownloads.contains {
                                    $0.repoId == item.repoId && $0.status == "downloading"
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
                                    Button(isDownloading ? "Downloading" : (alreadyLocal ? "Redownload" : "Download")) {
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
