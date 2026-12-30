import MacLLMOpCore
import SwiftUI

struct RunsInspectorView: View {
    @Environment(AppState.self) private var appState
    @State private var filterStatus = "all"
    @State private var showResumeSheet = false
    @State private var resumeMilestone = ""
    @State private var resumeGuidance = ""
    @State private var goalExpanded = false

    private var filteredRuns: [RunSummary] {
        switch filterStatus {
        case "completed": appState.runs.filter { $0.status == "completed" }
        case "failed": appState.runs.filter { $0.status == "failed" || $0.status == "blocked" }
        case "pdf": appState.runs.filter { $0.mode == "pdf" }
        default: appState.runs
        }
    }

    var body: some View {
        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth
            if narrow {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        filterBar
                        ForEach(filteredRuns) { run in
                            Button {
                                Task { await appState.loadRunDetail(run.runId) }
                            } label: {
                                runListRow(run)
                            }
                            .buttonStyle(.plain)
                        }
                        if let detail = appState.selectedRunDetail {
                            Divider()
                            runDetailView(detail)
                        }
                    }
                    .padding(12)
                }
            } else {
                HStack(spacing: 0) {
                    VStack(alignment: .leading, spacing: 0) {
                        filterBar
                            .padding(12)
                        Divider()
                        List(selection: Binding(
                            get: { appState.selectedRunId },
                            set: { id in
                                if let id { Task { await appState.loadRunDetail(id) } }
                            }
                        )) {
                            ForEach(filteredRuns) { run in
                                runListRow(run)
                                    .tag(run.runId)
                                    .listRowInsets(EdgeInsets(top: 6, leading: 10, bottom: 6, trailing: 10))
                            }
                        }
                        .listStyle(.inset)
                    }
                    .frame(width: 324)

                    Divider()

                    ScrollView {
                        if appState.isLoadingRunDetail {
                            ProgressView("Loading run evidence...")
                                .padding(40)
                        } else if let detail = appState.selectedRunDetail {
                            runDetailView(detail)
                                .padding(22)
                        } else {
                            pdfAndEmptyState
                                .padding(28)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
        }
        .sheet(isPresented: $showResumeSheet) {
            resumeSheet
        }
        .sheet(isPresented: Binding(
            get: { appState.showNewGoalSheet },
            set: { appState.showNewGoalSheet = $0 }
        )) {
            newGoalSheet
        }
        .onChange(of: appState.selectedRunId) {
            goalExpanded = false
        }
    }

    private var filterBar: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Runs")
                    .font(.headline)
                Text("(\(filteredRuns.count))")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Spacer()
                Button("New Goal") {
                    appState.showNewGoalSheet = true
                }
                .buttonStyle(PrimaryActionButtonStyle(compact: true))
            }
            Picker("Filter", selection: $filterStatus) {
                Text("All").tag("all")
                Text("Verified").tag("completed")
                Text("Blocked").tag("failed")
                Text("PDF").tag("pdf")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Runs filter")
        }
    }

    private func runListRow(_ run: RunSummary) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(MetricFormatting.displayRunName(run.runId))
                    .font(.callout.weight(.medium))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .help(run.runId)
                Spacer()
                StatusPill.forStatus(run.status)
            }
            Text(run.goal)
                .font(.caption)
                .foregroundStyle(HarnessPalette.inkSecondary)
                .lineLimit(2)
            HStack(spacing: 8) {
                Text(run.model ?? "Unmeasured")
                    .font(.caption2.monospaced())
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Text("·")
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Text(MetricFormatting.seconds(run.wallSeconds ?? run.workerElapsedSeconds))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Spacer()
                if let acc = run.milestoneAccepted, let tot = run.milestoneTotal {
                    Text("\(acc)/\(tot) milestones")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
            }
        }
        .padding(.vertical, 2)
    }

    private func runDetailView(_ detail: RunDetail) -> some View {
        let s = detail.summary
        return VStack(alignment: .leading, spacing: 18) {
            // Header
            HStack(alignment: .top, spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(s.runId)
                            .font(.title3.weight(.semibold))
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                        StatusPill.forStatus(s.status)
                    }
                    Text(s.goal)
                        .font(.callout)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .lineLimit(goalExpanded ? nil : 3)
                    if s.goal.count > 160 {
                        Button(goalExpanded ? "Show less" : "Show more") {
                            goalExpanded.toggle()
                        }
                        .buttonStyle(.link)
                        .font(.caption)
                    }
                }
                Spacer()
                HStack(spacing: 6) {
                    if let snap = detail.snapshotPath {
                        Button("Reveal snapshot") {
                            appState.revealInFinder(snap)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    if appState.jobs.contains(where: { $0.runId == s.runId && $0.status == "running" }) {
                        Button("Stop") {
                            Task { await appState.cancelRun(s.runId) }
                        }
                        .buttonStyle(.bordered)
                        .tint(HarnessPalette.statusDanger)
                        .controlSize(.small)
                    } else if s.resumeAvailable {
                        Button("Resume...") {
                            resumeMilestone = detail.milestones.first { $0.status != "accepted" }?.id ?? ""
                            resumeGuidance = ""
                            showResumeSheet = true
                        }
                        .buttonStyle(PrimaryActionButtonStyle(compact: true))
                    }
                }
            }

            // Metrics summary — strict honesty (no fake zeros)
            SurfacePanel(padding: 14) {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 125), spacing: 12)], alignment: .leading, spacing: 12) {
                    HonestMetricCell(label: "Selected width", value: MetricFormatting.concurrency(s.selectedConcurrency))
                    HonestMetricCell(label: "Highest verified", value: MetricFormatting.concurrency(s.highestVerifiedConcurrency))
                    HonestMetricCell(label: "Wall time", value: MetricFormatting.seconds(s.wallSeconds), detail: "Latest invocation")
                    HonestMetricCell(label: "Worker time", value: MetricFormatting.seconds(s.workerElapsedSeconds), detail: "Cumulative")
                    HonestMetricCell(label: "Model calls", value: MetricFormatting.count(s.modelCalls))
                    HonestMetricCell(label: "Tool calls", value: MetricFormatting.count(s.toolCalls))
                    HonestMetricCell(label: "Auto retries", value: MetricFormatting.count(s.automaticRetries))
                    HonestMetricCell(label: "Regressions blocked", value: MetricFormatting.count(s.regressionsBlocked))
                }
            }

            let hasAcceptedProgress = (s.acceptedSnapshot != nil)
                && (s.acceptedSnapshot != "initial")
                && ((s.milestoneAccepted ?? 0) > 0)
            if hasAcceptedProgress, let hash = s.acceptedSnapshotHash {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.seal.fill")
                        .foregroundStyle(HarnessPalette.statusVerified)
                    Text("Accepted snapshot:")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Text(s.acceptedSnapshot ?? "—")
                        .font(.caption.monospaced())
                    Text("SHA-256 \(MetricFormatting.shortHash(hash))")
                        .font(.caption2.monospaced())
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .textSelection(.enabled)
                    Spacer()
                }
            } else {
                HStack(spacing: 8) {
                    Image(systemName: "circle.dashed")
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Text("No progress accepted")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    if let snap = s.acceptedSnapshot {
                        Text("(baseline: \(snap))")
                            .font(.caption2.monospaced())
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    if let hash = s.acceptedSnapshotHash {
                        Text("SHA-256 \(MetricFormatting.shortHash(hash))")
                            .font(.caption2.monospaced())
                            .foregroundStyle(HarnessPalette.inkSecondary)
                            .textSelection(.enabled)
                    }
                    Spacer()
                }
            }

            if let err = s.errorMessage, !err.isEmpty {
                SurfacePanel(padding: 12) {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(HarnessPalette.statusDanger)
                        Text(err)
                            .font(.callout.monospaced())
                            .textSelection(.enabled)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            // Milestones & Attempts
            if !detail.milestones.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Milestones (\(detail.milestones.count))")
                        .font(.headline)
                    ForEach(detail.milestones) { ms in
                        SurfacePanel(padding: 12) {
                            VStack(alignment: .leading, spacing: 8) {
                                HStack {
                                    Text(ms.id)
                                        .font(.callout.weight(.semibold))
                                    StatusPill.forStatus(ms.status)
                                    Spacer()
                                    Text("\(ms.attempts.count) attempt(s)")
                                        .font(.caption.monospacedDigit())
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                }
                                if !ms.description.isEmpty {
                                    Text(ms.description)
                                        .font(.caption)
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                }
                                if !ms.owns.isEmpty {
                                    Text("Owns: \(ms.owns.joined(separator: ", "))")
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                }
                                ForEach(Array(ms.attempts.enumerated()), id: \.offset) { idx, att in
                                    HStack(spacing: 8) {
                                        Text("#\(att.attempt ?? (idx + 1))")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                            .frame(width: 22, alignment: .leading)
                                        attemptStatusPill(att)
                                        Spacer()
                                        Text(MetricFormatting.seconds(att.durationSeconds))
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                    .padding(.leading, 8)
                                }
                            }
                        }
                    }
                }
            }

            // Baseline checks with sandbox evidence
            if !detail.baselineChecks.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Baseline checks")
                        .font(.headline)
                    SurfacePanel(padding: 0) {
                        VStack(spacing: 0) {
                            ForEach(Array(detail.baselineChecks.enumerated()), id: \.element.id) { idx, chk in
                                HStack(spacing: 8) {
                                    Image(systemName: chk.passed ? "checkmark.circle.fill" : "xmark.circle")
                                        .foregroundStyle(chk.passed ? HarnessPalette.statusVerified : HarnessPalette.statusWarning)
                                    Text(chk.id)
                                        .font(.callout.monospaced())
                                    Spacer()
                                    if chk.sandboxed == true {
                                        StatusPill(label: "sandbox-exec", tone: .verified, showDot: false)
                                    }
                                    if chk.network == "denied" {
                                        StatusPill(label: "offline", tone: .neutral, showDot: false)
                                    }
                                    Text(MetricFormatting.seconds(chk.durationSeconds))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(HarnessPalette.inkSecondary)
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                if idx < detail.baselineChecks.count - 1 {
                                    Divider().padding(.leading, 12)
                                }
                            }
                        }
                    }
                }
            }

            // Phase 1 PDF/Browser evidence section
            if !appState.pdfEvidence.isEmpty {
                pdfEvidenceSection
            }
        }
    }

    private var pdfEvidenceSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("PDF & browser verification evidence")
                .font(.headline)
            SurfacePanel(padding: 0) {
                VStack(spacing: 0) {
                    ForEach(Array(appState.pdfEvidence.prefix(4).enumerated()), id: \.element.id) { idx, ev in
                        HStack {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(ev.label)
                                    .font(.callout.weight(.medium))
                                HStack(spacing: 10) {
                                    if let api = ev.apiPassed {
                                        Text("API \(api.passed)/\(api.total)")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                    if let ws = ev.workspacePassed {
                                        Text("Workspace \(ws.passed)/\(ws.total)")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                    if let gemma = ev.gemmaCalls {
                                        Text("\(gemma) Gemma calls")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                }
                            }
                            Spacer()
                            StatusPill(label: ev.passed ? "Passed" : "Unverified", tone: ev.passed ? .verified : .warning)
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 9)
                        if idx < min(3, appState.pdfEvidence.count - 1) {
                            Divider().padding(.leading, 12)
                        }
                    }
                }
            }
        }
    }

    private var pdfAndEmptyState: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Select a run to inspect its milestones, regressions, and verification evidence.")
                .foregroundStyle(HarnessPalette.inkSecondary)
            if !appState.pdfEvidence.isEmpty {
                pdfEvidenceSection
            }
        }
    }

    private func attemptStatusPill(_ att: AttemptRecord) -> StatusPill {
        if att.accepted == true {
            return StatusPill(label: "Accepted", tone: .verified)
        }
        if att.regressionDetected == true {
            return StatusPill(label: "Regression blocked", tone: .danger)
        }
        switch att.status {
        case "completed":
            return StatusPill(label: "Completed", tone: .accent)
        case "failed":
            return StatusPill(label: "Failed", tone: .danger)
        default:
            return StatusPill(label: (att.status ?? "Attempt").capitalized, tone: .neutral)
        }
    }

    private var resumeSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Resume run")
                .font(.headline)
            Text("Optionally target a blocked milestone with a short operator guidance note.")
                .font(.callout)
                .foregroundStyle(HarnessPalette.inkSecondary)
            TextField("Milestone ID (optional)", text: $resumeMilestone)
                .textFieldStyle(.roundedBorder)
            TextField("Guidance note (optional, max 1200 bytes)", text: $resumeGuidance, axis: .vertical)
                .lineLimit(2...5)
                .textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Cancel") { showResumeSheet = false }
                    .keyboardShortcut(.cancelAction)
                Button("Resume") {
                    if let id = appState.selectedRunId {
                        Task {
                            await appState.resumeRun(
                                runId: id,
                                milestone: resumeMilestone.isEmpty ? nil : resumeMilestone,
                                guidance: resumeGuidance.isEmpty ? nil : resumeGuidance
                            )
                        }
                    }
                    showResumeSheet = false
                }
                .buttonStyle(PrimaryActionButtonStyle(compact: true))
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 420)
    }

    private var newGoalSheet: some View {
        @Bindable var state = appState
        return VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("New verified goal (Harness profiles)")
                    .font(.headline)
                if let active = appState.activeEndpoint, !active.modelId.isEmpty {
                    Text("Active MacLLMOp model: \(active.modelId)")
                        .font(.caption2.monospaced())
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
            }
            TextField("Describe the feature or bug fix", text: $state.goalText, axis: .vertical)
                .lineLimit(2...4)
                .textFieldStyle(.roundedBorder)
            HStack {
                Text(appState.selectedProjectPath.isEmpty ? "No project folder selected" : appState.selectedProjectPath)
                    .font(.caption.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                Button("Choose folder...") {
                    if let picked = appState.chooseFolder() {
                        appState.selectedProjectPath = picked
                    }
                }
                .controlSize(.small)
            }
            HStack {
                Picker("Agent", selection: $state.selectedBackend) {
                    Text("OpenCode (sandboxed)").tag("opencode")
                    Text("Pi RPC (sandboxed)").tag("pi")
                }
                Picker("Profile", selection: $state.selectedModel) {
                    if appState.profiles.isEmpty {
                        Text("Qwen3.8-27B").tag("qwen")
                        Text("Inkling-2-Mini").tag("inkling")
                    } else {
                        ForEach(appState.profiles) { profile in
                            Text(profile.name).tag(profile.id)
                        }
                    }
                }
            }
            if !appState.selectedModelRuntimeReady, let reason = appState.selectedModelMissingReason {
                Text(reason)
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.statusWarning)
            }
            HStack {
                Spacer()
                Button("Cancel") { appState.showNewGoalSheet = false }
                    .keyboardShortcut(.cancelAction)
                Button("Start verified run") {
                    Task { await appState.startGoalRun() }
                }
                .buttonStyle(PrimaryActionButtonStyle(compact: true))
                .disabled(
                    !appState.selectedModelRuntimeReady
                    || appState.selectedProjectPath.isEmpty
                    || appState.goalText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                )
            }
        }
        .padding(20)
        .frame(width: 480)
    }
}
