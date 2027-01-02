import MacLLMOpCore
import SwiftUI

struct QuickConnectPalette: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    @FocusState private var isSearchFocused: Bool
    @State private var query = ""
    @State private var selectedIndex = 0

    private struct PaletteAction: Identifiable {
        let id: String
        let symbol: String
        let title: String
        let subtitle: String
        let isEnabled: Bool
        let run: () -> Void

        init(
            id: String, symbol: String, title: String, subtitle: String,
            isEnabled: Bool = true, run: @escaping () -> Void
        ) {
            self.id = id
            self.symbol = symbol
            self.title = title
            self.subtitle = subtitle
            self.isEnabled = isEnabled
            self.run = run
        }
    }

    private var actions: [PaletteAction] {
        var list: [PaletteAction] = []
        let busy = appState.isConnectingAll || appState.isSyncingHarnesses || !appState.busyConnectorIds.isEmpty
        if matches("connect all agents") {
            list.append(PaletteAction(
                id: "connect-all", symbol: "bolt.fill",
                title: "Connect all installed agents...",
                subtitle: "Explicit probe & write · automatic registration stays opt-in",
                isEnabled: !busy && appState.bridgeConnected
            ) {
                dismiss()
                appState.requestConnectAll(requiresConfirmation: true)
            })
        }
        if matches("sync harnesses") || matches("sync opt-in") {
            list.append(PaletteAction(
                id: "sync-harnesses", symbol: "arrow.triangle.2.circlepath",
                title: "Sync opted-in harnesses",
                subtitle: "Only OpenCode/Pi with automatic registration enabled; others are skipped/manual",
                isEnabled: !busy && appState.bridgeConnected
            ) {
                dismiss()
                Task { await appState.syncAllHarnesses() }
            })
        }
        for item in appState.connectors.filter({ matches($0.name) || matches($0.id) }) {
            let canConnect = item.detected && !item.connected && !busy
            let title: String
            let subtitle: String
            if item.connected {
                title = "Inspect \(item.name)"
                if item.connectorAutoRegisterSupported {
                    let modelCount = item.connectorAvailableModels.count
                    subtitle = modelCount > 0
                        ? "\(item.protocolName) · \(modelCount) model(s) · \(item.connectorAutoRegisterEnabled ? "auto-register on" : "manual registration")"
                        : "\(item.protocolName) · no verified models registered yet"
                } else {
                    subtitle = "\(item.protocolName) · manual setup"
                }
            } else if !item.detected {
                title = "Inspect \(item.name)"
                subtitle = "Not installed · open setup details"
            } else if busy {
                title = "Inspect \(item.name)"
                subtitle = "Another connector operation is running · open inspector"
            } else {
                title = "Connect \(item.name)"
                subtitle = "\(item.protocolName) · " + (item.connectorAutoRegisterSupported
                    ? "explicit connect writes verified models"
                    : "manual setup")
            }
            list.append(PaletteAction(
                id: "connector-\(item.id)", symbol: connectorIconName(item.id),
                title: title,
                subtitle: subtitle
            ) {
                dismiss()
                appState.selectedConnectorId = item.id
                appState.selectedSection = .harnesses
                if canConnect && !appState.isConnectingAll && !appState.isSyncingHarnesses && appState.busyConnectorIds.isEmpty {
                    Task { await appState.connectConnector(item.id) }
                }
            })
        }
        list.append(PaletteAction(id: "divider", symbol: "", title: "", subtitle: "", run: {}))
        for section in NavSection.allCases.filter({ matches($0.rawValue) }) {
            list.append(PaletteAction(
                id: "nav-\(section.rawValue)", symbol: section.symbol,
                title: "Go to \(section.rawValue)", subtitle: "⌘\(section.shortcutKey.character)"
            ) {
                appState.selectedSection = section
                dismiss()
            })
        }
        return list
    }

    private var selectableIndices: [Int] {
        actions.indices.filter { actions[$0].id != "divider" }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "magnifyingglass")
                    .foregroundStyle(HarnessPalette.inkSecondary)
                TextField("Jump to a view or connect an agent...", text: $query)
                    .textFieldStyle(.plain)
                    .font(.body)
                    .focused($isSearchFocused)
                    .onChange(of: query) { selectedIndex = 0 }
                    .onSubmit { activateSelected() }
                Text("ESC")
                    .font(.caption2.monospaced().weight(.semibold))
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .fill(HarnessPalette.surfaceSubtle)
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 4, style: .continuous)
                            .strokeBorder(HarnessPalette.hairline, lineWidth: 1)
                    )
                    .accessibilityHidden(true)
            }
            .padding(14)

            Divider()

            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        if selectableIndices.isEmpty {
                            VStack(spacing: 6) {
                                Image(systemName: "magnifyingglass")
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                                Text("No matching commands")
                                    .font(.callout.weight(.medium))
                                    .foregroundStyle(HarnessPalette.inkPrimary)
                                Text("Try searching for a harness name or view.")
                                    .font(.caption)
                                    .foregroundStyle(HarnessPalette.inkSecondary)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 28)
                        } else {
                            ForEach(Array(actions.enumerated()), id: \.element.id) { idx, action in
                                if action.id == "divider" {
                                    Divider().padding(.vertical, 4)
                                } else {
                                    let highlighted = selectedIndex == idx
                                    paletteRow(
                                        symbol: action.symbol, title: action.title, subtitle: action.subtitle,
                                        highlighted: highlighted, showReturn: highlighted,
                                        isEnabled: action.isEnabled
                                    ) {
                                        action.run()
                                    }
                                    .id(action.id)
                                    .onHover { hovering in
                                        if hovering { selectedIndex = idx }
                                    }
                                }
                            }
                        }
                    }
                    .padding(8)
                }
                .frame(maxHeight: 340)
                .onChange(of: selectedIndex) {
                    guard actions.indices.contains(selectedIndex), actions[selectedIndex].id != "divider" else { return }
                    withAnimation(.easeOut(duration: 0.12)) {
                        proxy.scrollTo(actions[selectedIndex].id, anchor: .center)
                    }
                }
            }
        }
        .frame(width: 460)
        .background(HarnessPalette.surface)
        .onAppear { isSearchFocused = true; selectedIndex = selectableIndices.first ?? 0 }
        .onKeyPress(.escape) {
            dismiss()
            return .handled
        }
        .onKeyPress(.downArrow) {
            moveSelection(1)
            return .handled
        }
        .onKeyPress(.upArrow) {
            moveSelection(-1)
            return .handled
        }
    }

    private func moveSelection(_ delta: Int) {
        let indices = selectableIndices
        guard !indices.isEmpty else { return }
        if let pos = indices.firstIndex(of: selectedIndex) {
            selectedIndex = indices[(pos + delta + indices.count) % indices.count]
        } else {
            selectedIndex = indices[0]
        }
    }

    private func activateSelected() {
        guard selectableIndices.contains(selectedIndex), actions[selectedIndex].isEnabled else { return }
        actions[selectedIndex].run()
    }

    private func matches(_ text: String) -> Bool {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return q.isEmpty || text.lowercased().contains(q)
    }

    private func paletteRow(
        symbol: String, title: String, subtitle: String,
        highlighted: Bool, showReturn: Bool, isEnabled: Bool,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: symbol)
                    .foregroundStyle(HarnessPalette.accentBlue)
                    .frame(width: 22)
                VStack(alignment: .leading, spacing: 1) {
                    Text(title)
                        .font(.callout.weight(.medium))
                        .foregroundStyle(HarnessPalette.inkPrimary)
                    Text(subtitle)
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
                Spacer()
                if showReturn {
                    Image(systemName: "return")
                        .font(.caption2)
                        .foregroundStyle(HarnessPalette.inkSecondary)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .contentShape(Rectangle())
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(highlighted ? HarnessPalette.accentBlue.opacity(0.12) : Color.clear)
            )
        }
        .buttonStyle(.plain)
        .disabled(!isEnabled)
        .opacity(isEnabled ? 1 : 0.45)
    }
}
