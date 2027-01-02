import MacLLMOpCore
import SwiftUI

struct RunsInspectorView: View {
    @Environment(AppState.self) private var appState
    @State private var filterStatus = "all"
    @State private var showResumeSheet = false
    @State private var resumeMilestone = ""
    @State private var resumeGuidance = ""
    @State private var goalExpanded = false
    @State private var showInternalDetails = false

    private var filteredRuns: [RunSummary] {
        switch filterStatus {
        case "active":
            appState.runs.filter { RunPresentation.isActive($0.status) }
        case "completed":
            appState.runs.filter { $0.status.lowercased() == "completed" }
        case "attention":
            appState.runs.filter { RunPresentation.needsAttention($0.status) }
        case "pdf":
            appState.runs.filter { $0.mode == "pdf" }
        default:
            appState.runs
        }
    }

    var body: some View {
        GeometryReader { geo in
            let narrow = geo.size.width < LayoutMetrics.compactWidth
            if narrow {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        filterBar
                        if filteredRuns.isEmpty {
                            runsEmptyCard(compact: true)
                        } else {
                            ForEach(filteredRuns) { run in
                                Button {
                                    Task { await appState.loadRunDetail(run.runId) }
                                } label: {
                                    runListRow(run)
                                }
                                .buttonStyle(.plain)
                            }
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
                        if filteredRuns.isEmpty {
                            runsEmptyCard(compact: false)
                                .padding(12)
                        } else {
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
                    }
                    .frame(minWidth: 260, idealWidth: 324, maxWidth: 360)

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
            showInternalDetails = false
        }
    }

    // MARK: - Filter and empty states

    private var filterBar: some View {
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack {
                    runsHeading
                    Spacer(minLength: 8)
                    newGoalButton
                }
                VStack(alignment: .leading, spacing: 8) {
                    runsHeading
                    newGoalButton
                }
            }
            Picker("Filter", selection: $filterStatus) {
                Text("All").tag("all")
                Text("Active").tag("active")
                Text("Completed").tag("completed")
                Text("Needs attention").tag("attention")
                Text("PDF").tag("pdf")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Runs filter")
        }
    }

    private var runsHeading: some View {
        HStack {
            Text("Runs")
                .font(.headline)
            Text("(\(filteredRuns.count))")
                .font(.caption.monospacedDigit())
                .foregroundStyle(HarnessPalette.inkSecondary)
        }
    }

    private var newGoalButton: some View {
        Button("New Goal") {
            appState.showNewGoalSheet = true
        }
        .buttonStyle(PrimaryActionButtonStyle(compact: true))
        .disabled(appState.isRuntimeBusy)
        .help(appState.isRuntimeBusy ? "Wait for the current setup to finish before starting a run" : "Start a new verified goal")
    }

    private func runsEmptyCard(compact: Bool) -> some View {
        let hasAnyRuns = !appState.runs.isEmpty
        return EmptyStateCard(
            icon: hasAnyRuns ? "line.3.horizontal.decrease.circle" : "checklist",
            title: hasAnyRuns ? "No runs match this filter" : "No verified runs yet",
            message: hasAnyRuns
                ? "Choose All to see every recorded run, or start a new verified goal to create one."
                : "Describe a feature or bug fix, choose a project folder, and MacLLMOp will run it with the selected model and verification checks.",
            primaryTitle: hasAnyRuns ? "Show All Runs" : "New Goal",
            primaryAction: {
                if hasAnyRuns {
                    filterStatus = "all"
                } else {
                    appState.showNewGoalSheet = true
                }
            },
            compact: compact
        )
    }

    // MARK: - Run list

    private func runListRow(_ run: RunSummary) -> some View {
        let title = run.goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? MetricFormatting.displayRunName(run.runId)
            : run.goal
        return VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .top, spacing: 6) {
                Text(title)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .lineLimit(2)
                    .help(title)
                Spacer(minLength: 4)
                outcomePill(run.status)
            }
            Text("Model: \(RunPresentation.modelLabel(run.model))")
                .font(.caption)
                .foregroundStyle(HarnessPalette.inkSecondary)
                .lineLimit(1)
                .truncationMode(.middle)
            HStack(spacing: 8) {
                Text(MetricFormatting.seconds(run.wallSeconds ?? run.workerElapsedSeconds))
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(HarnessPalette.inkSecondary)
                if let acc = run.milestoneAccepted, let tot = run.milestoneTotal {
                    Text("·")
                        .foregroundStyle(HarnessPalette.inkSecondary)
                    Text("\(acc)/\(tot) milestones")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
                if run.resumeAvailable {
                    Text("Resume available")
                        .font(.caption2.weight(.medium))
                        .foregroundStyle(HarnessPalette.accentText)
                }
            }
        }
        .padding(.vertical, 2)
    }

    // MARK: - Run detail: outcome first

    private func runDetailView(_ detail: RunDetail) -> some View {
        let s = detail.summary
        let guidance = RunPresentation.failureGuidance(
            status: s.status,
            errorMessage: s.errorMessage,
            lastError: detail.lastError
        )
        return VStack(alignment: .leading, spacing: 16) {
            // Outcome header
            VStack(alignment: .leading, spacing: 10) {
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .top, spacing: 12) {
                        outcomeHeading(s)
                        Spacer(minLength: 8)
                        runHeaderActions(s, detail: detail, guidance: guidance, compact: false)
                    }
                    VStack(alignment: .leading, spacing: 10) {
                        outcomeHeading(s)
                        runHeaderActions(s, detail: detail, guidance: guidance, compact: true)
                    }
                }
            }

            // Human-readable failure reason and recovery come before internal data
            if let guidance {
                recoveryPanel(guidance, summary: s, detail: detail)
            }

            // Milestones are outcomes; attempt internals stay collapsed
            if !detail.milestones.isEmpty {
                milestonesSection(detail.milestones)
            }

            // Collapse metrics, hashes, raw errors and verification internals
            SurfacePanel(padding: 14) {
                DisclosureGroup(isExpanded: $showInternalDetails) {
                    VStack(alignment: .leading, spacing: 14) {
                        internalMetrics(s)
                        snapshotProgress(detail)
                        if !detail.baselineChecks.isEmpty {
                            baselineChecksPanel(detail.baselineChecks)
                        }
                        TechnicalDetailsDisclosure(
                            title: "Run identifiers and paths",
                            text: runIdentityText(detail)
                        )
                    }
                    .padding(.top, 10)
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Internal execution details")
                            .font(.callout.weight(.medium))
                            .foregroundStyle(HarnessPalette.inkPrimary)
                        Text("Worker metrics, verification checks, snapshot hashes and file paths")
                            .font(.caption)
                            .foregroundStyle(HarnessPalette.inkSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .accessibilityLabel("Internal execution details, collapsed")
            }

            if !appState.pdfEvidence.isEmpty {
                pdfEvidenceSection
            }
        }
    }

    private func outcomeHeading(_ s: RunSummary) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(s.goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? MetricFormatting.displayRunName(s.runId) : s.goal)
                    .font(.title3.weight(.semibold))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .lineLimit(goalExpanded ? nil : 3)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                outcomePill(s.status)
            }
            if s.goal.count > 160 {
                Button(goalExpanded ? "Show less" : "Show more") {
                    goalExpanded.toggle()
                }
                .buttonStyle(.link)
                .font(.caption)
            }
            HStack(spacing: 5) {
                Text("Model used")
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                Text(RunPresentation.modelLabel(s.model))
                    .font(.callout.weight(.medium))
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(RunPresentation.modelLabel(s.model))
            }
            if let acc = s.milestoneAccepted, let tot = s.milestoneTotal {
                Text("\(acc) of \(tot) milestones accepted")
                    .font(.caption)
                    .foregroundStyle(HarnessPalette.inkSecondary)
            }
        }
    }

    @ViewBuilder
    private func runHeaderActions(_ s: RunSummary, detail: RunDetail, guidance: RecoveryGuidance?, compact: Bool) -> some View {
        let running = appState.jobs.contains(where: { $0.runId == s.runId && $0.status == "running" })
        let actions = HStack(spacing: 8) {
            if running {
                Button("Stop Run") {
                    Task { await appState.cancelRun(s.runId) }
                }
                .buttonStyle(SecondaryActionButtonStyle(compact: compact))
                .disabled(appState.isRuntimeBusy)
            } else if guidance == nil, s.resumeAvailable {
                Button("Resume Run") {
                    openResumeSheet(detail)
                }
                .buttonStyle(PrimaryActionButtonStyle(compact: compact))
                .disabled(appState.isRuntimeBusy)
            }
            if let snap = detail.snapshotPath {
                Button("Reveal Snapshot") {
                    appState.revealInFinder(snap)
                }
                .buttonStyle(SecondaryActionButtonStyle(compact: compact))
            }
        }
        if compact {
            ViewThatFits(in: .horizontal) {
                actions
                VStack(alignment: .leading, spacing: 8) {
                    if running {
                        Button("Stop Run") { Task { await appState.cancelRun(s.runId) } }
                            .buttonStyle(SecondaryActionButtonStyle(compact: true))
                            .disabled(appState.isRuntimeBusy)
                    } else if guidance == nil, s.resumeAvailable {
                        Button("Resume Run") { openResumeSheet(detail) }
                            .buttonStyle(PrimaryActionButtonStyle(compact: true))
                            .disabled(appState.isRuntimeBusy)
                    }
                    if let snap = detail.snapshotPath {
                        Button("Reveal Snapshot") { appState.revealInFinder(snap) }
                            .buttonStyle(SecondaryActionButtonStyle(compact: true))
                    }
                }
            }
        } else {
            actions
        }
    }

    private func outcomePill(_ status: String) -> StatusPill {
        let tone: StatusPill.Tone = {
            switch status.lowercased() {
            case "running", "cancelling": .accent
            case "completed": .verified
            case "blocked": .warning
            case "failed": .danger
            default: .neutral
            }
        }()
        return StatusPill(label: RunPresentation.statusLabel(status), tone: tone)
    }

    // MARK: - Recovery

    private func recoveryPanel(_ guidance: RecoveryGuidance, summary: RunSummary, detail: RunDetail) -> some View {
        SurfacePanel(padding: 14) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Image(systemName: summary.status.lowercased() == "blocked" ? "pause.circle.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(summary.status.lowercased() == "blocked" ? HarnessPalette.statusWarning : HarnessPalette.statusDanger)
                    Text(guidance.title)
                        .font(.headline)
                        .foregroundStyle(HarnessPalette.inkPrimary)
                }
                Text(guidance.explanation)
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                Text(guidance.suggestion)
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 8) {
                    if summary.resumeAvailable {
                        Button(guidance.actionTitle) {
                            openResumeSheet(detail)
                        }
                        .buttonStyle(PrimaryActionButtonStyle(compact: true))
                        .disabled(appState.isRuntimeBusy)
                    } else {
                        Button("Retry from New Goal") {
                            prepareRetry(summary)
                        }
                        .buttonStyle(PrimaryActionButtonStyle(compact: true))
                        .disabled(appState.isRuntimeBusy)
                    }
                    if let technical = guidance.technicalDetail {
                        TechnicalDetailsDisclosure(title: "Technical details", text: technical)
                    }
                }
                if !summary.resumeAvailable {
                    Text("This run cannot resume automatically. Retry opens a new goal with the same description and folder so you can review it before starting.")
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func openResumeSheet(_ detail: RunDetail) {
        resumeMilestone = detail.milestones.first { $0.status != "accepted" }?.id ?? ""
        resumeGuidance = ""
        showResumeSheet = true
    }

    private func prepareRetry(_ summary: RunSummary) {
        appState.goalText = summary.goal
        if let project = summary.project?.trimmingCharacters(in: .whitespacesAndNewlines), !project.isEmpty {
            appState.selectedProjectPath = project
        }
        if let model = summary.model?.trimmingCharacters(in: .whitespacesAndNewlines), !model.isEmpty,
           appState.profiles.contains(where: { $0.id == model }) {
            appState.selectedModel = model
        }
        appState.showNewGoalSheet = true
    }

    // MARK: - Milestones (outcomes only)

    private func milestonesSection(_ milestones: [MilestoneRecord]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Milestones (\(milestones.count))")
                .font(.headline)
            SurfacePanel(padding: 0) {
                VStack(spacing: 0) {
                    ForEach(Array(milestones.enumerated()), id: \.element.id) { idx, ms in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: milestoneIcon(ms.status))
                                    .foregroundStyle(milestoneColor(ms.status))
                                    .frame(width: 18)
                                    .padding(.top, 1)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(ms.description.isEmpty ? MetricFormatting.displayRunName(ms.id) : ms.description)
                                        .font(.callout.weight(.medium))
                                        .foregroundStyle(HarnessPalette.inkPrimary)
                                        .fixedSize(horizontal: false, vertical: true)
                                    if ms.description.isEmpty {
                                        Text(ms.id)
                                            .font(.caption2.monospaced())
                                            .foregroundStyle(HarnessPalette.inkSecondary)
                                    }
                                }
                                Spacer(minLength: 8)
                                StatusPill(
                                    label: RunPresentation.statusLabel(ms.status),
                                    tone: milestoneTone(ms.status)
                                )
                            }
                            TechnicalDetailsDisclosure(
                                title: "Attempt details (\(ms.attempts.count))",
                                text: milestoneTechnicalText(ms)
                            )
                            .padding(.leading, 26)
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                        if idx < milestones.count - 1 {
                            Divider().padding(.leading, 12)
                        }
                    }
                }
            }
        }
    }

    private func milestoneTechnicalText(_ ms: MilestoneRecord) -> String {
        var lines = ["Milestone: \(ms.id)", "Status: \(ms.status)"]
        if !ms.owns.isEmpty { lines.append("Owns: \(ms.owns.joined(separator: ", "))") }
        if !ms.dependsOn.isEmpty { lines.append("Depends on: \(ms.dependsOn.joined(separator: ", "))") }
        if let snapshot = ms.acceptedSnapshot { lines.append("Accepted snapshot: \(snapshot)") }
        if ms.attempts.isEmpty {
            lines.append("No attempts recorded.")
        } else {
            for (idx, att) in ms.attempts.enumerated() {
                var parts = ["Attempt \(att.attempt ?? idx + 1)", att.status ?? "unknown"]
                if att.accepted == true { parts.append("accepted") }
                if att.regressionDetected == true { parts.append("regression blocked") }
                if let d = att.durationSeconds { parts.append(String(format: "%.1fs", d)) }
                if let calls = att.modelCalls { parts.append("\(calls) model calls") }
                if let tools = att.toolCalls { parts.append("\(tools) tool calls") }
                if let errs = att.toolErrors, errs > 0 { parts.append("\(errs) tool errors") }
                if let error = att.error, !error.isEmpty { parts.append("error: \(error)") }
                lines.append(parts.joined(separator: " · "))
            }
        }
        return lines.joined(separator: "\n")
    }

    private func milestoneTone(_ status: String) -> StatusPill.Tone {
        switch status.lowercased() {
        case "accepted", "completed": .verified
        case "running", "in_progress": .accent
        case "blocked", "pending": .warning
        case "failed": .danger
        default: .neutral
        }
    }

    private func milestoneColor(_ status: String) -> Color {
        switch milestoneTone(status) {
        case .verified: HarnessPalette.statusVerified
        case .warning: HarnessPalette.statusWarning
        case .danger: HarnessPalette.statusDanger
        case .accent: HarnessPalette.accentText
        case .neutral: HarnessPalette.inkSecondary
        }
    }

    private func milestoneIcon(_ status: String) -> String {
        switch status.lowercased() {
        case "accepted", "completed": "checkmark.circle.fill"
        case "running", "in_progress": "circle.dotted"
        case "blocked": "pause.circle.fill"
        case "failed": "xmark.circle.fill"
        default: "circle"
        }
    }

    // MARK: - Internal execution details

    private func internalMetrics(_ s: RunSummary) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Execution metrics")
                .font(.caption.weight(.semibold))
                .foregroundStyle(HarnessPalette.inkSecondary)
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
    }

    private func snapshotProgress(_ detail: RunDetail) -> some View {
        let s = detail.summary
        let hasAcceptedProgress = (s.acceptedSnapshot != nil)
            && (s.acceptedSnapshot != "initial")
            && ((s.milestoneAccepted ?? 0) > 0)
        return VStack(alignment: .leading, spacing: 6) {
            Text("Accepted snapshot")
                .font(.caption.weight(.semibold))
                .foregroundStyle(HarnessPalette.inkSecondary)
            if hasAcceptedProgress, let hash = s.acceptedSnapshotHash {
                HStack(spacing: 8) {
                    Image(systemName: "checkmark.seal.fill")
                        .foregroundStyle(HarnessPalette.statusVerified)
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
        }
    }

    private func baselineChecksPanel(_ checks: [BaselineCheckRecord]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Baseline checks")
                .font(.caption.weight(.semibold))
                .foregroundStyle(HarnessPalette.inkSecondary)
            SurfacePanel(padding: 0) {
                VStack(spacing: 0) {
                    ForEach(Array(checks.enumerated()), id: \.element.id) { idx, chk in
                        HStack(spacing: 8) {
                            Image(systemName: chk.passed ? "checkmark.circle.fill" : "xmark.circle")
                                .foregroundStyle(chk.passed ? HarnessPalette.statusVerified : HarnessPalette.statusWarning)
                            Text(chk.id)
                                .font(.callout.monospaced())
                            Spacer()
                            if chk.sandboxed == true {
                                StatusPill(label: "sandboxed", tone: .verified, showDot: false)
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
                        if idx < checks.count - 1 {
                            Divider().padding(.leading, 12)
                        }
                    }
                }
            }
        }
    }

    private func runIdentityText(_ detail: RunDetail) -> String {
        let s = detail.summary
        var lines = [
            "Run ID: \(s.runId)",
            "Source: \(s.source)",
            "Mode: \(s.mode)",
            "Status: \(s.status)",
        ]
        if let model = s.model { lines.append("Model: \(model)") }
        if let project = s.project { lines.append("Project: \(project)") }
        if let created = s.createdAt { lines.append("Created: \(created)") }
        if let updated = s.updatedAt { lines.append("Updated: \(updated)") }
        lines.append("Run directory: \(detail.directory)")
        if let snap = detail.snapshotPath { lines.append("Snapshot path: \(snap)") }
        if let err = s.errorMessage, !err.isEmpty { lines.append("Raw error: \(err)") }
        return lines.joined(separator: "\n")
    }

    // MARK: - Verification evidence and empty state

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
            EmptyStateCard(
                icon: "checklist",
                title: appState.runs.isEmpty ? "No runs to inspect yet" : "Select a run to see its outcome",
                message: appState.runs.isEmpty
                    ? "Start a verified goal to see the model used, accepted milestones, the reason for any failure, and recovery actions here."
                    : "Choose a run from the list to see its model, outcome, milestones, recovery actions and verification evidence.",
                primaryTitle: appState.runs.isEmpty ? "New Goal" : nil,
                primaryAction: appState.runs.isEmpty ? { appState.showNewGoalSheet = true } : nil,
                compact: true
            )
            if !appState.pdfEvidence.isEmpty {
                pdfEvidenceSection
            }
        }
    }

    // MARK: - Sheets

    private var resumeSheet: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Resume run")
                .font(.headline)
            Text("Continue from the last accepted milestone. Optionally target a blocked milestone with a short operator guidance note.")
                .font(.callout)
                .foregroundStyle(HarnessPalette.inkSecondary)
                .fixedSize(horizontal: false, vertical: true)
            TextField("Milestone (optional)", text: $resumeMilestone)
                .textFieldStyle(.roundedBorder)
            TextField("Guidance note (optional, max 1200 bytes)", text: $resumeGuidance, axis: .vertical)
                .lineLimit(2...5)
                .textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Cancel") { showResumeSheet = false }
                    .keyboardShortcut(.cancelAction)
                Button("Resume Run") {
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
                .disabled(appState.isRuntimeBusy)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(minWidth: 360, idealWidth: 420, maxWidth: 520)
    }

    private var newGoalSheet: some View {
        @Bindable var state = appState
        return VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text("New verified goal")
                    .font(.headline)
                if let active = appState.activeEndpoint, !active.modelId.isEmpty {
                    let activeName = appState.localModels.first { $0.id == active.modelId || $0.name == active.modelId }?.name
                    Text("Active model: \(activeName ?? active.modelId)")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(active.modelId)
                }
            }
            TextField("Describe the feature or bug fix", text: $state.goalText, axis: .vertical)
                .lineLimit(2...4)
                .textFieldStyle(.roundedBorder)
            HStack {
                if appState.selectedProjectPath.isEmpty {
                    Text("No project folder selected")
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                } else {
                    Text(URL(fileURLWithPath: appState.selectedProjectPath).lastPathComponent)
                        .font(.caption.weight(.medium))
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(appState.selectedProjectPath)
                }
                Spacer()
                Button("Choose Folder...") {
                    if let picked = appState.chooseFolder() {
                        appState.selectedProjectPath = picked
                    }
                }
                .buttonStyle(SecondaryActionButtonStyle(compact: true))
            }
            HStack {
                Picker("Agent", selection: $state.selectedBackend) {
                    Text("OpenCode (sandboxed)").tag("opencode")
                    Text("Pi RPC (sandboxed)").tag("pi")
                }
                Picker("Model", selection: $state.selectedModel) {
                    if appState.profiles.isEmpty {
                        Text("No models available").tag("")
                    } else {
                        ForEach(appState.profiles) { profile in
                            Text(profile.name).tag(profile.id)
                        }
                    }
                }
            }
            if !appState.selectedModelRuntimeReady, let reason = appState.selectedModelMissingReason {
                let guidance = ErrorPresentation.describe(reason, fallbackTitle: "The selected model is not ready")
                VStack(alignment: .leading, spacing: 3) {
                    Text(guidance.title)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(HarnessPalette.statusWarning)
                    Text(guidance.suggestion)
                        .font(.caption)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
            }
            HStack {
                Spacer()
                Button("Cancel") { appState.showNewGoalSheet = false }
                    .keyboardShortcut(.cancelAction)
                Button("Start Verified Run") {
                    Task { await appState.startGoalRun() }
                }
                .buttonStyle(PrimaryActionButtonStyle(compact: true))
                .disabled(
                    !appState.selectedModelRuntimeReady
                    || appState.selectedProjectPath.isEmpty
                    || appState.goalText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    || appState.isRuntimeBusy
                )
            }
        }
        .padding(20)
        .frame(minWidth: 400, idealWidth: 480, maxWidth: 560)
    }
}
