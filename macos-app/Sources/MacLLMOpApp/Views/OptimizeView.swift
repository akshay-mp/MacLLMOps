import MacLLMOpCore
import SwiftUI

private enum TuningEditorMode: String, CaseIterable, Identifiable {
    case recommended = "Recommended"
    case advanced = "Advanced"

    var id: String { rawValue }
}

struct OptimizeView: View {
    @Environment(AppState.self) private var appState

    @State private var editorMode: TuningEditorMode = .recommended
    @State private var goalChoice: TuningGoalScope = .maximumSpeed
    @State private var showReceipts = true
    @State private var showRestoreConfirmation = false

    // MARK: - Model identity

    private var activeModelId: String? {
        trimmed(appState.activeEndpoint?.modelId)
    }

    private var tuningModelId: String? {
        trimmed(appState.tuningModelId) ?? activeModelId
    }

    private var tuningEntry: LocalModelEntry? {
        guard let tuningModelId else { return nil }
        return appState.localModels.first {
            TuningGuidance.exactModelMatch($0.id, tuningModelId)
        }
    }

    private var optimization: OptimizationState? {
        appState.dashboard?.optimization
    }

    private var hardwareRuntime: HardwareRuntimeSnapshot? {
        appState.dashboard?.hardwareRuntime
    }

    private var techniques: [OptimizationTechnique] {
        guard !isInspectingInactive else { return [] }
        return optimization?.techniques ?? []
    }

    private var isInspectingInactive: Bool {
        guard let tuningModelId else { return false }
        guard let activeModelId else { return true }
        return !TuningGuidance.exactModelMatch(tuningModelId, activeModelId)
    }

    private var activeEndpoint: ActiveEndpointInfo? {
        appState.activeEndpoint ?? optimization?.active
    }

    // MARK: - Engine state (actual running identity, never merely configured/listed)

    private var runtimeState: String? {
        hardwareRuntime?.runtime?.state
    }

    private var isEngineRunning: Bool {
        guard let runtimeState else { return false }
        return runtimeState == "running_managed" || runtimeState == "running_external"
    }

    private var isEngineTransitioning: Bool {
        runtimeState == "starting" || runtimeState == "stopping"
    }

    private var runningModelId: String? {
        guard isEngineRunning else { return nil }
        return trimmed(hardwareRuntime?.runtime?.model)
    }

    private var isRunningConfirmedForTuning: Bool {
        TuningGuidance.exactModelMatch(runningModelId, tuningModelId)
    }

    private var ojasrunOnline: Bool {
        hardwareRuntime?.ojasrunOnline == true
    }

    private var engineSummary: String {
        guard ojasrunOnline else { return "OjasRun offline" }
        guard let runtime = hardwareRuntime?.runtime else {
            return "OjasRun did not report runtime state"
        }
        let state = runtime.state ?? "unknown"
        let configuredModel = trimmed(runtime.model)
        if isEngineRunning {
            return "\(configuredModel ?? "model not reported") · \(state)"
        }
        if isEngineTransitioning {
            return "\(state) · configured model: \(configuredModel ?? "none")"
        }
        return "\(state) · configured model: \(configuredModel ?? "none") (not running)"
    }

    // MARK: - Goal selection

    private var savedGoalToken: String? {
        guard !isInspectingInactive else { return nil }
        return TuningGuidance.goalToken(from: activeEndpoint?.activeTechniques ?? [])
    }

    private var explicitGoalToken: String? {
        TuningGuidance.goalToken(from: Array(appState.enabledTechniqueIds))
    }

    private var selectedGoalToken: String {
        TuningGuidance.normalizeEngineGoal(explicitGoalToken)
            ?? TuningGuidance.normalizeEngineGoal(savedGoalToken)
            ?? TuningGoalScope.maximumSpeed.engineGoal
    }

    private var selectedGoalScope: TuningGoalScope? {
        let token = selectedGoalToken
        if let choiceToken = TuningGuidance.normalizeEngineGoal(goalChoice.engineGoal),
           choiceToken == token {
            return goalChoice
        }
        return TuningGoalScope.matching(engineGoal: token)
    }

    private var savedGoalDisplay: String {
        guard let savedGoalToken else {
            return "None saved yet (solo_fast applies by default)"
        }
        return savedGoalToken
    }

    private var goalHasPendingSelection: Bool {
        let saved = TuningGuidance.normalizeEngineGoal(savedGoalToken)
            ?? TuningGoalScope.maximumSpeed.engineGoal
        return selectedGoalToken != saved
    }

    // MARK: - Technique selection vs engine-confirmed state

    private var editableTechniqueIDs: Set<String> {
        Set(
            techniques
                .filter { TuningGuidance.isEditableTechnique(id: $0.id, status: $0.status) }
                .map(\.id)
        )
    }

    private var selectedEditableIDs: Set<String> {
        TuningGuidance.selectedTechniqueIDs(appState.enabledTechniqueIds)
            .intersection(editableTechniqueIDs)
    }

    private var engineAppliedEditableIDs: Set<String> {
        var statuses: [String: String] = [:]
        var liveActive: [String: Bool] = [:]
        for tech in techniques {
            statuses[tech.id] = tech.status
            liveActive[tech.id] = tech.liveActive == true
        }
        return TuningGuidance.appliedEditableIDs(
            techniqueIDs: techniques.map(\.id),
            statuses: statuses,
            liveActive: liveActive
        )
    }

    private var pendingTechniqueChanges: (enable: [String], disable: [String]) {
        TuningGuidance.pendingChanges(
            selected: selectedEditableIDs,
            applied: engineAppliedEditableIDs
        )
    }

    private var visibleTechniques: [OptimizationTechnique] {
        switch editorMode {
        case .advanced:
            return techniques
        case .recommended:
            return techniques.filter {
                TuningGuidance.role(forTechniqueID: $0.id) != .readOnly
            }
        }
    }

    // MARK: - Apply gating

    private var applyBlockReason: String? {
        if appState.isOptimizing {
            return "An optimization run is in progress."
        }
        if appState.isRuntimeBusy {
            return "Another setup, optimization, or harness operation is running. Wait for it to finish."
        }
        if !appState.bridgeConnected {
            return "MacLLMOp bridge is not connected."
        }
        guard let tuningModelId else {
            return "Select a model in Models before tuning."
        }
        guard let activeModelId else {
            return "No active model is selected. Activate \(tuningModelId) in Models first."
        }
        if !TuningGuidance.exactModelMatch(tuningModelId, activeModelId) {
            return "\(tuningModelId) is not the active model (\(activeModelId)). Activate it in Models before applying changes."
        }
        if isEngineTransitioning {
            return "OjasRun is \(runtimeState ?? "transitioning"). Wait for the engine to settle before applying changes."
        }
        if isEngineRunning && runningModelId == nil {
            return "OjasRun reports a running engine but not which model. Apply is blocked until its identity is confirmed."
        }
        if let runningModelId, !TuningGuidance.exactModelMatch(runningModelId, tuningModelId) {
            return "OjasRun is running \(runningModelId), not \(tuningModelId). Changes are blocked so they are never applied to a different engine."
        }
        if optimization == nil {
            return "No tuning state has been loaded from the bridge yet."
        }
        return nil
    }

    private var applyButtonTitle: String {
        if appState.isOptimizing { return "Applying..." }
        if isInspectingInactive { return "Apply Disabled" }
        if isRunningConfirmedForTuning {
            return appState.runProbeOnOptimize ? "Apply & Probe" : "Apply Recipe"
        }
        return "Save Recipe"
    }

    private var applyButtonHelp: String {
        if let reason = applyBlockReason { return reason }
        if isRunningConfirmedForTuning && appState.runProbeOnOptimize {
            return "Applies the selected goal and techniques to OjasRun, then probes the selected model if the engine confirms the change."
        }
        if isRunningConfirmedForTuning {
            return "Applies the selected goal and techniques to OjasRun without a live probe. A change is reported live only when OjasRun confirms it."
        }
        return "Saves this model's recipe. No matching running engine is confirmed, so changes are not claimed live."
    }

    private var runProbeBinding: Binding<Bool> {
        Binding(
            get: { appState.runProbeOnOptimize },
            set: { appState.runProbeOnOptimize = $0 }
        )
    }

    private var autoRaiseWiredLimitBinding: Binding<Bool> {
        Binding(
            get: { appState.autoRaiseWiredLimitOnLoad },
            set: { appState.autoRaiseWiredLimitOnLoad = $0 }
        )
    }

    // MARK: - Body

    var body: some View {
        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    header
                    targetStatusCard
                    if tuningModelId == nil {
                        emptyModelCard
                    } else if isInspectingInactive {
                        inactiveModelCard
                    } else {
                        goalCard
                        techniqueSection
                        if let rec = appState.lastOptimizeReceipt,
                           TuningGuidance.exactModelMatch(rec.modelId, tuningModelId) {
                            latestResultCard(rec)
                        }
                    }
                    nextSteps
                    historySection
                }
                .padding(narrow ? 12 : 22)
            }
        }
        .alert("Restore engine defaults for this model?", isPresented: $showRestoreConfirmation) {
            Button("Restore Defaults", role: .destructive) {
                restoreDefaults()
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(
                "This saves and requests solo_fast, concurrency 1, draft decoding off, and OjasRun's separate paged SSD expert-weight cache on for \(tuningModelId ?? "the active model"). It does not treat Auto-KVzip as SSD storage. OjasRun must confirm the change before anything is reported live."
            )
        }
    }

    // MARK: - Header

    private var header: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Optimize & Tune")
                        .font(.title2.weight(.semibold))
                    Text("Saved goals and techniques are per model. OjasRun confirms what is actually running; result, listed, and verified profiles are kept distinct.")
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
                Picker("View", selection: $editorMode) {
                    ForEach(TuningEditorMode.allCases) { mode in
                        Text(mode.rawValue).tag(mode)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .frame(width: 210)
                .accessibilityLabel("Tuning detail level")
            }

            HStack(spacing: 10) {
                Button {
                    applyTuning()
                } label: {
                    HStack(spacing: 6) {
                        if appState.isOptimizing {
                            ProgressView().controlSize(.small)
                        } else {
                            Image(systemName: "wand.and.stars")
                        }
                        Text(applyButtonTitle)
                    }
                }
                .buttonStyle(PrimaryActionButtonStyle())
                .disabled(applyBlockReason != nil)
                .help(applyButtonHelp)

                Button {
                    showRestoreConfirmation = true
                } label: {
                    Label("Restore Defaults", systemImage: "arrow.counterclockwise")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(applyBlockReason != nil)
                .help("Restore the model's recipe and OjasRun defaults. Requires confirmation.")

                Toggle("Live latency probe", isOn: runProbeBinding)
                    .font(.caption)
                    .toggleStyle(.checkbox)
                    .disabled(isInspectingInactive || appState.isOptimizing)
                    .help("When enabled, applies the change and probes the selected model. A failed or skipped probe is never reported as verified.")

                if let reason = applyBlockReason {
                    Label(reason, systemImage: "lock.fill")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.statusWarning)
                        .lineLimit(2)
                } else if !isInspectingInactive {
                    Text(selectionSummary)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
            }
        }
    }

    private var selectionSummary: String {
        let selected = selectedEditableIDs.count
        let applied = engineAppliedEditableIDs.count
        let pending = pendingTechniqueChanges
        var parts = [
            "\(selected) editable technique(s) selected",
            "\(applied) confirmed live for the running engine",
            "probe \(appState.runProbeOnOptimize ? "on" : "off")",
        ]
        if !pending.enable.isEmpty || !pending.disable.isEmpty {
            var changes: [String] = []
            if !pending.enable.isEmpty {
                changes.append("enable " + pending.enable.map(techniqueTitle).joined(separator: ", "))
            }
            if !pending.disable.isEmpty {
                changes.append("disable " + pending.disable.map(techniqueTitle).joined(separator: ", "))
            }
            parts.append("pending: " + changes.joined(separator: "; "))
        }
        if goalHasPendingSelection {
            parts.append("goal \(savedGoalDisplay) → \(selectedGoalToken) pending")
        }
        return parts.joined(separator: " · ")
    }

    // MARK: - Target and engine status

    private var targetStatusCard: some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 12) {
                    Image(systemName: "cpu")
                        .font(.title3)
                        .foregroundStyle(HarnessPalette.accentBlue)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(tuningModelId ?? "No model selected")
                            .font(.callout.weight(.semibold))
                            .foregroundStyle(HarnessPalette.inkPrimary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Text(
                            tuningModelId == nil
                                ? "Choose a local model in Models, then open Advanced Tuning."
                                : "Tuning target\(isInspectingInactive ? " (inactive — inspection only)" : "")"
                        )
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    Spacer()
                    if isInspectingInactive {
                        StatusPill(label: "Inspect only", tone: .warning)
                    } else if let serveState = activeEndpoint?.serveState {
                        serveStatePill(serveState)
                    }
                    Button("Models") {
                        appState.selectedSection = .models
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }

                Divider()

                VStack(alignment: .leading, spacing: 6) {
                    statusRow(
                        title: "OjasRun",
                        value: ojasrunOnline
                            ? "Online at \(hardwareRuntime?.ojasrunUrl ?? "local gateway")"
                            : (hardwareRuntime?.ojasrunError ?? "Offline"),
                        tone: ojasrunOnline ? .verified : .neutral
                    )
                    statusRow(
                        title: "Active model",
                        value: activeModelId ?? "None selected",
                        tone: activeModelId == nil ? .warning : .accent
                    )
                    statusRow(
                        title: "Running engine",
                        value: engineSummary,
                        tone: runningTone
                    )
                    HStack(spacing: 8) {
                        Text("Engine identity")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(HarnessPalette.inkSecondary)
                            .frame(width: 112, alignment: .leading)
                        runningIdentityPill
                        if let runtime = hardwareRuntime?.runtime,
                           let maxConc = runtime.maxConcurrentRequests {
                            Text("max concurrency \(maxConc)")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(HarnessPalette.inkSecondary)
                        }
                        Spacer()
                    }
                    if let activeEndpoint {
                        HStack(spacing: 8) {
                            Text("Selection source")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(HarnessPalette.inkSecondary)
                                .frame(width: 112, alignment: .leading)
                            Text(activeEndpoint.source)
                                .font(.caption.monospaced())
                                .foregroundStyle(HarnessPalette.inkSecondary)
                            if let last = activeEndpoint.lastOptimizedAt {
                                Text("· last recipe \(MetricFormatting.relativeTimestamp(last))")
                                    .font(.caption)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                        }
                    }
                }

                if !isInspectingInactive && tuningModelId != nil {
                    Divider()
                    savedSelectionSummary
                }
            }
        }
    }

    private var runningTone: StatusPill.Tone {
        if !ojasrunOnline { return .neutral }
        if isRunningConfirmedForTuning { return .verified }
        if isEngineRunning && runningModelId != nil { return .warning }
        if isEngineRunning || isEngineTransitioning { return .warning }
        return .neutral
    }

    private var runningIdentityPill: StatusPill {
        if !ojasrunOnline {
            return StatusPill(label: "OjasRun offline", tone: .neutral, showDot: false)
        }
        if isEngineTransitioning {
            return StatusPill(label: "Engine \(runtimeState ?? "transitioning")", tone: .warning)
        }
        if isEngineRunning {
            if let runningModelId {
                return TuningGuidance.exactModelMatch(runningModelId, tuningModelId)
                    ? StatusPill(label: "Matches tuning target", tone: .verified)
                    : StatusPill(label: "Different model running", tone: .warning)
            }
            return StatusPill(label: "Model identity not reported", tone: .warning)
        }
        return StatusPill(label: "No engine running", tone: .neutral, showDot: false)
    }

    private var savedSelectionSummary: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("Saved for this model")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Text("goal: \(savedGoalDisplay)")
                    .font(.caption.monospaced())
                    .foregroundStyle(HarnessPalette.inkPrimary)
                Spacer()
            }
            let savedTechniques = TuningGuidance.selectedTechniqueIDs(
                Set(activeEndpoint?.activeTechniques ?? [])
            ).sorted()
            Text(
                savedTechniques.isEmpty
                    ? "No optional techniques saved; defaults apply."
                    : "Techniques: " + savedTechniques.map(techniqueTitle).joined(separator: ", ")
            )
            .font(.caption)
            .foregroundStyle(HarnessPalette.inkSecondary)
            Text("Saved selections are not live until OjasRun confirms them on the running model. Pending or restart-required changes stay marked below.")
                .font(.caption2)
                .foregroundStyle(HarnessPalette.inkSecondary)
        }
    }

    private func statusRow(title: String, value: String, tone: StatusPill.Tone) -> some View {
        HStack(spacing: 8) {
            Text(title)
                .font(.caption.weight(.medium))
                .foregroundStyle(HarnessPalette.inkSecondary)
                .frame(width: 112, alignment: .leading)
            Text(value)
                .font(.caption.monospaced())
                .foregroundStyle(HarnessPalette.inkPrimary)
                .lineLimit(1)
                .truncationMode(.middle)
            Spacer()
        }
    }

    private func serveStatePill(_ state: String) -> StatusPill {
        switch state {
        case "serving":
            // Serving is confirmed only by a running engine serving this exact model.
            if ojasrunOnline && isEngineRunning && isRunningConfirmedForTuning {
                return StatusPill(label: "Gateway serving confirmed", tone: .verified)
            }
            if ojasrunOnline && isEngineRunning {
                return StatusPill(label: "Different model running", tone: .warning)
            }
            return StatusPill(label: "Not serving · engine stopped", tone: .neutral, showDot: false)
        case "pending_serve":
            return StatusPill(label: "Not serving yet", tone: .warning)
        case "none":
            return StatusPill(label: "No serving state", tone: .neutral, showDot: false)
        default:
            return StatusPill(label: state.replacingOccurrences(of: "_", with: " "), tone: .warning)
        }
    }

    // MARK: - Empty / inactive model inspection

    private var emptyModelCard: some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 8) {
                Text("No model selected")
                    .font(.headline)
                Text("Choose and activate a local model in Models before tuning it.")
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Button("Open Models") {
                    appState.selectedSection = .models
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var inactiveModelCard: some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "eye")
                        .foregroundStyle(HarnessPalette.statusWarning)
                    Text("Inspecting \(tuningModelId ?? "inactive model") without changing the engine")
                        .font(.headline)
                }
                Text("This model is not the active model. The bridge only reports goal and technique state for the active model, so editing is disabled here and nothing is applied to a different engine.")
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)

                if let entry = tuningEntry {
                    VStack(alignment: .leading, spacing: 5) {
                        modelMetadataRow("Library status", libraryStatusLabel(entry))
                        modelMetadataRow("Runtime state", entry.runtimeState ?? "unreported")
                        modelMetadataRow("Profile verified", entry.profileVerified == true ? "Verified" : "Not verified")
                        modelMetadataRow(
                            "Format",
                            [entry.format, entry.quantization].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " · ")
                        )
                        if let path = entry.path, !path.isEmpty {
                            modelMetadataRow("Path", path)
                        }
                    }
                    .padding(10)
                    .background(
                        RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(HarnessPalette.surfaceSubtle)
                    )
                } else {
                    Text("No library entry matched this exact model id.")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }

                HStack(spacing: 8) {
                    if let activeModelId {
                        Button("Switch to Active Model") {
                            appState.tuningModelId = activeModelId
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .help("Tune \(activeModelId), the model currently selected in MacLLMOp.")
                    }
                    Button("Open Models") {
                        appState.selectedSection = .models
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func modelMetadataRow(_ label: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label)
                .font(.caption.weight(.medium))
                .foregroundStyle(HarnessPalette.inkSecondary)
                .frame(width: 120, alignment: .leading)
            Text(value)
                .font(.caption.monospaced())
                .foregroundStyle(HarnessPalette.inkPrimary)
                .textSelection(.enabled)
                .lineLimit(2)
                .truncationMode(.middle)
            Spacer()
        }
    }

    private func libraryStatusLabel(_ entry: LocalModelEntry) -> String {
        if entry.live { return "Running" }
        switch entry.runtimeState {
        case "verified": return "Verified profile (on demand)"
        case "listed": return "Listed in gateway (not running)"
        case "on_demand": return "Profile available (on demand)"
        case "stopped": return "Stopped"
        default: return entry.runtimeState ?? "Unreported"
        }
    }

    // MARK: - Goal

    private var goalCard: some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(alignment: .firstTextBaseline) {
                    Text("Workload goal")
                        .font(.headline)
                    Spacer()
                    if goalHasPendingSelection {
                        StatusPill(label: "Selection pending", tone: .warning)
                    }
                }

                HStack(spacing: 6) {
                    ForEach(TuningGoalScope.allCases) { scope in
                        Button(scope.title) {
                            goalChoice = scope
                            applyGoalSelection(scope.engineGoal)
                        }
                        .buttonStyle(SelectionChipStyle(selected: selectedGoalScope == scope))
                        .help(scope.explanation)
                    }
                    Spacer()
                }

                if selectedGoalScope == nil {
                    Text("Saved recipe uses \(savedGoalDisplay), which is not one of these presets. It is kept on Apply unless you choose a different goal.")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.statusWarning)
                } else if let scope = selectedGoalScope {
                    Text(scope.explanation)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }

                HStack(spacing: 8) {
                    Text("Saved")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Text(savedGoalDisplay)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Spacer()
                }
            }
        }
    }

    // MARK: - Techniques

    private var techniqueSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                Text("Techniques")
                    .font(.headline)
                Text("\(selectedEditableIDs.count) selected · \(engineAppliedEditableIDs.count) engine-confirmed")
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Spacer()
                Button("Recommended") {
                    applyRecommendedTechniques()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Select the supported editable defaults for this engine without touching read-only gateway settings.")
                Button("None") {
                    setSelectedTechniqueIDs([])
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Clear optional technique selections. The chosen goal is preserved.")
            }

            if editorMode == .recommended {
                Text("Recommended shows editable controls and host GPU memory. Gateway boot controls (Priority Lanes, helper offload, and in-memory Auto-KVzip) are read-only here; switch to Advanced to inspect them.")
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }

            if techniques.isEmpty {
                SurfacePanel(padding: 14) {
                    Text("No optimization techniques are reported by the bridge yet.")
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
            } else {
                SurfacePanel(padding: 0) {
                    VStack(spacing: 0) {
                        let list = visibleTechniques
                        ForEach(Array(list.enumerated()), id: \.element.id) { idx, tech in
                            techniqueRow(tech)
                            if idx < list.count - 1 {
                                Divider().padding(.leading, 14)
                            }
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func techniqueRow(_ tech: OptimizationTechnique) -> some View {
        let role = TuningGuidance.role(forTechniqueID: tech.id)
        let isEditable = role == .editable
            && TuningGuidance.isEditableTechnique(id: tech.id, status: tech.status)

        HStack(alignment: .top, spacing: 12) {
            if isEditable {
                Toggle("", isOn: techniqueBinding(tech))
                    .labelsHidden()
                    .accessibilityLabel(techniqueTitle(tech.id))
                    .toggleStyle(.switch)
                    .tint(HarnessPalette.accentBlue)
                    .controlSize(.small)
                    .padding(.top, 2)
            }

            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(techniqueTitle(tech.id))
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                    techniquePill(tech)
                    if role != .editable {
                        StatusPill(
                            label: role == .hostLevel ? "Host setting" : "Read-only",
                            tone: .neutral,
                            showDot: false
                        )
                    }
                }
                Text("\(tech.name) · \(tech.id)")
                    .font(.caption2.monospaced())
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Text(TuningGuidance.techniqueImpact(for: tech.id))
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)

                if let reason = TuningGuidance.readOnlyReason(for: tech.id, status: tech.status) {
                    Text(reason)
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }

                if isEditable {
                    let selected = selectedEditableIDs.contains(tech.id)
                    let live = tech.liveActive == true
                    if selected && tech.status == "pending_restart" {
                        Label("Restart required before OjasRun reports this live.", systemImage: "arrow.clockwise")
                            .font(.caption2)
                            .foregroundStyle(HarnessPalette.statusWarning)
                    } else if selected && !live {
                        Label(
                            isRunningConfirmedForTuning
                                ? "Selected, but OjasRun has not confirmed this on the running engine."
                                : "Selected and saved only; no matching running engine confirmed this live.",
                            systemImage: "exclamationmark.triangle"
                        )
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.statusWarning)
                    } else if !selected && live {
                        Label("Currently on in OjasRun. Enable here and Apply to keep it selected, or leave off and Apply to request disabling.", systemImage: "info.circle")
                            .font(.caption2)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                }

                if tech.id == "metal_wired_limit" {
                    Toggle("Auto-prompt on model load", isOn: autoRaiseWiredLimitBinding)
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        .padding(.top, 2)
                        .disabled(appState.isRuntimeBusy)
                }
            }

            Spacer()

            if tech.id == "metal_wired_limit" && (appState.needsWiredLimitBoost || tech.status != "active") {
                let target = appState.recommendedWiredLimitMB ?? 42000
                Button {
                    Task { _ = await appState.applyMetalWiredLimit(interactive: true) }
                } label: {
                    HStack(spacing: 5) {
                        if appState.isApplyingWiredLimit {
                            ProgressView().controlSize(.small)
                            Text("Raising...")
                        } else {
                            Image(systemName: "lock.open")
                            Text("Raise to \(target) MB...")
                        }
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(appState.isRuntimeBusy || appState.isApplyingWiredLimit)
                .help("Triggers the native macOS Touch ID / administrator password prompt to raise iogpu.wired_limit_mb. This is separate from recipe switches.")
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .accessibilityElement(children: .contain)
    }

    private func techniqueBinding(_ tech: OptimizationTechnique) -> Binding<Bool> {
        Binding(
            get: { selectedEditableIDs.contains(tech.id) },
            set: { isOn in
                var next = selectedEditableIDs
                if isOn {
                    next.insert(tech.id)
                } else {
                    next.remove(tech.id)
                }
                setSelectedTechniqueIDs(next)
            }
        )
    }

    private func techniquePill(_ tech: OptimizationTechnique) -> StatusPill {
        let role = TuningGuidance.role(forTechniqueID: tech.id)
        if role == .hostLevel || tech.id == "metal_wired_limit" {
            switch tech.status {
            case "active": return StatusPill(label: "Host setting active", tone: .neutral, showDot: false)
            case "requires_sudo": return StatusPill(label: "Needs admin", tone: .warning)
            default: return StatusPill(label: TuningGuidance.statusLabel(tech.status), tone: .neutral, showDot: false)
            }
        }
        let isEditable = role == .editable
            && TuningGuidance.isEditableTechnique(id: tech.id, status: tech.status)
        if isEditable {
            switch tech.status {
            case "active":
                return StatusPill(label: "Engine confirmed", tone: .verified)
            case "configured":
                return StatusPill(label: "Selected only", tone: .warning)
            case "pending_restart":
                return StatusPill(label: "Restart required", tone: .warning)
            case "ready":
                return tech.liveActive == true
                    ? StatusPill(label: "On in engine", tone: .verified)
                    : StatusPill(label: "Available", tone: .accent)
            case "unsupported":
                return StatusPill(label: "Unsupported", tone: .warning)
            case "unavailable":
                return StatusPill(label: "OjasRun offline", tone: .neutral, showDot: false)
            default:
                return StatusPill(label: TuningGuidance.statusLabel(tech.status), tone: .neutral, showDot: false)
            }
        }
        switch tech.status {
        case "active":
            return StatusPill(label: "On in OjasRun (read-only)", tone: .neutral, showDot: false)
        case "read_only":
            return StatusPill(label: "Read-only", tone: .neutral, showDot: false)
        case "unsupported":
            return StatusPill(label: "Unsupported", tone: .warning)
        case "requires_sudo":
            return StatusPill(label: "Needs admin", tone: .warning)
        case "unavailable":
            return StatusPill(label: "OjasRun offline", tone: .neutral, showDot: false)
        case "pending_restart":
            return StatusPill(label: "Restart required", tone: .warning)
        default:
            return StatusPill(label: TuningGuidance.statusLabel(tech.status), tone: .neutral, showDot: false)
        }
    }

    private func techniqueTitle(_ id: String) -> String {
        if id.hasPrefix("goal:") {
            return "Goal \(id.dropFirst("goal:".count))"
        }
        if id == "restore_defaults" {
            return "Engine defaults"
        }
        switch id {
        case "metal_wired_limit": return "GPU memory limit"
        case "speculative_decoding", "dflash2": return "Draft decoding"
        case "rw_concurrency": return "Parallel request handling"
        case "auto_kvzip": return "In-memory long-session compression"
        case "priority_lanes": return "Interactive request priority"
        case "helper_offload": return "Background helper offload"
        default: return id
        }
    }

    // MARK: - Actions

    private func applyTuning() {
        guard applyBlockReason == nil, let tuningModelId else { return }
        var payload = selectedEditableIDs
        payload.insert("goal:\(selectedGoalToken)")
        appState.enabledTechniqueIds = payload
        Task {
            await appState.runOptimizationPipeline(modelId: tuningModelId)
        }
    }

    private func restoreDefaults() {
        guard applyBlockReason == nil, let tuningModelId else { return }
        let previous = appState.enabledTechniqueIds
        let previousReceiptId = appState.lastOptimizeReceipt?.id
        appState.enabledTechniqueIds = ["restore_defaults"]
        Task {
            await appState.runOptimizationPipeline(modelId: tuningModelId)
            let receiptChanged = appState.lastOptimizeReceipt?.id != previousReceiptId
            if receiptChanged, let opt = appState.dashboard?.optimization {
                let selected = opt.techniques
                    .filter {
                        TuningGuidance.isEditableTechnique(id: $0.id, status: $0.status) && $0.enabled
                    }
                    .map(\.id)
                var next = Set(selected)
                let goal = TuningGuidance.goalToken(from: opt.active.activeTechniques) ?? "solo_fast"
                let normalizedGoal = TuningGuidance.normalizeEngineGoal(goal) ?? "solo_fast"
                next.insert("goal:\(normalizedGoal)")
                goalChoice = TuningGoalScope.matching(engineGoal: normalizedGoal) ?? .maximumSpeed
                appState.enabledTechniqueIds = next
            } else if !receiptChanged {
                // The pipeline was rejected before reaching the bridge; restore the edits.
                appState.enabledTechniqueIds = previous
            }
        }
    }

    private func applyGoalSelection(_ engineGoal: String) {
        var next = Set(appState.enabledTechniqueIds.filter { !$0.hasPrefix("goal:") })
        next.insert("goal:\(engineGoal)")
        appState.enabledTechniqueIds = next
    }

    private func setSelectedTechniqueIDs(_ ids: Set<String>) {
        var next = Set(appState.enabledTechniqueIds.filter { $0.hasPrefix("goal:") })
        next.formUnion(ids)
        appState.enabledTechniqueIds = next
    }

    private func applyRecommendedTechniques() {
        var ids: Set<String> = []
        for tech in techniques where TuningGuidance.isEditableTechnique(id: tech.id, status: tech.status) {
            if tech.id == "rw_concurrency" {
                ids.insert(tech.id)
            } else if tech.id == "speculative_decoding" && tech.liveActive == true {
                ids.insert(tech.id)
            }
        }
        setSelectedTechniqueIDs(ids)
    }

    private func trimmed(_ value: String?) -> String? {
        guard let value else { return nil }
        let cleaned = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return cleaned.isEmpty ? nil : cleaned
    }

    // MARK: - Results and per-model history

    private func latestResultCard(_ rec: OptimizationReceipt) -> some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    receiptPill(rec)
                    Text("Latest run for \(rec.modelId)")
                        .font(.callout.weight(.semibold))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    Text(MetricFormatting.relativeTimestamp(rec.createdAt))
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                receiptDetails(rec)
            }
        }
    }

    private var historySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            let modelReceipts = TuningGuidance.receiptsMatching(
                optimization?.receipts ?? [],
                modelId: tuningModelId
            )
            SurfacePanel(padding: 12) {
                DisclosureGroup(isExpanded: $showReceipts) {
                    if tuningModelId == nil {
                        Text("Select a model to see its run history.")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                            .padding(.top, 8)
                    } else if modelReceipts.isEmpty {
                        Text("No optimization runs recorded for \(tuningModelId ?? "this model") yet.")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                            .padding(.top, 8)
                    } else {
                        VStack(alignment: .leading, spacing: 8) {
                            ForEach(Array(modelReceipts.enumerated()), id: \.element.id) { idx, rec in
                                historyRow(rec)
                                if idx < modelReceipts.count - 1 {
                                    Divider()
                                }
                            }
                        }
                        .padding(.top, 8)
                    }
                } label: {
                    HStack(spacing: 8) {
                        Text("Per-model history")
                            .font(.callout.weight(.semibold))
                        Text(tuningModelId ?? "No model")
                            .font(.caption.monospaced())
                            .foregroundStyle(HarnessPalette.inkSecondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Text("\(modelReceipts.count) run(s)")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                }
            }
        }
    }

    private func historyRow(_ rec: OptimizationReceipt) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                receiptPill(rec)
                Text(rec.modelId)
                    .font(.caption.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                if let probe = rec.probe, probe.ok {
                    Text(probeSummary(probe))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Text(MetricFormatting.relativeTimestamp(rec.createdAt))
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            receiptDetails(rec)
        }
    }

    private func receiptPill(_ rec: OptimizationReceipt) -> StatusPill {
        switch rec.status {
        case "verified":
            return StatusPill(label: "Probe verified", tone: .verified)
        case "configured":
            return StatusPill(label: "Saved only · not confirmed live", tone: rec.runtimeApplied == true ? .verified : .neutral, showDot: rec.runtimeApplied == true)
        case "applied_unverified":
            return StatusPill(label: "Applied · probe unverified", tone: .warning)
        case "failed":
            return StatusPill(label: "Failed", tone: .danger)
        default:
            return StatusPill.forStatus(rec.status)
        }
    }

    @ViewBuilder
    private func receiptDetails(_ rec: OptimizationReceipt) -> some View {
        let techniques = TuningGuidance.selectedTechniqueIDs(Set(rec.techniques)).sorted()
        Text(
            techniques.isEmpty
                ? "Techniques: engine defaults / none"
                : "Techniques: " + techniques.map(techniqueTitle).joined(separator: ", ")
        )
        .font(.caption)
        .foregroundStyle(HarnessPalette.inkSecondary)

        HStack(spacing: 8) {
            if let applied = rec.runtimeApplied {
                Label(
                    applied ? "Runtime config confirmed by OjasRun" : "Runtime config not confirmed",
                    systemImage: applied ? "checkmark.seal.fill" : "exclamationmark.triangle"
                )
                .font(.caption2)
                .foregroundStyle(applied ? HarnessPalette.statusVerified : HarnessPalette.statusWarning)
            } else {
                Text("Runtime confirmation unavailable")
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
            if let error = rec.runtimeApplyError, !error.isEmpty {
                Text("· \(error)")
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.statusWarning)
                    .lineLimit(2)
            }
        }

        if let probe = rec.probe {
            if probe.ok {
                Text("Probe: \(probeSummary(probe))")
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            } else {
                Text("Probe not verified: \(probe.reason ?? "no reason reported")")
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.statusWarning)
            }
        } else {
            Text("Probe: not run")
                .font(.caption2)
                .foregroundStyle(HarnessPalette.inkSecondary)
        }
    }

    private func probeSummary(_ probe: OptimizationProbeResult) -> String {
        var parts: [String] = []
        if let ms = probe.latencyMs {
            parts.append(MetricFormatting.latencyMs(ms))
        }
        if let tps = probe.tokensPerSecond {
            parts.append(String(format: "%.1f tok/s", tps))
        }
        if let model = probe.modelProbed, !model.isEmpty {
            parts.append(model)
        }
        return parts.isEmpty ? "probe succeeded" : parts.joined(separator: " · ")
    }

    // MARK: - Next steps

    private var nextSteps: some View {
        HStack(spacing: 10) {
            Button {
                appState.dashboardMode = .beforeAfter
                appState.selectedSection = .dashboard
            } label: {
                Label("View Before vs. After", systemImage: "chart.bar.xaxis")
            }
            .buttonStyle(.bordered)

            Button {
                appState.selectedSection = .harnesses
            } label: {
                Label("Connect to Harnesses", systemImage: "cable.connector")
            }
            .buttonStyle(PrimaryActionButtonStyle(compact: true))

            Spacer()
        }
    }
}
