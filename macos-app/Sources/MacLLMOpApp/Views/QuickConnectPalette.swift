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
        let run: () -> Void
    }

    private var actions: [PaletteAction] {
        var list: [PaletteAction] = []
        if matches("connect all agents") {
            list.append(PaletteAction(
                id: "connect-all", symbol: "bolt.fill",
                title: "Connect all installed agents...",
                subtitle: "OpenCode, Pi, OpenBot, Claude, Hermes, Local Models"
            ) {
                dismiss()
                appState.requestConnectAll(requiresConfirmation: true)
            })
        }
        for item in appState.connectors.filter({ matches($0.name) || matches($0.id) }) {
            list.append(PaletteAction(
                id: "connector-\(item.id)", symbol: connectorIconName(item.id),
                title: item.connected ? "Inspect \(item.name)" : "Connect \(item.name)",
                subtitle: item.version ?? item.protocolName
            ) {
                dismiss()
                appState.selectedConnectorId = item.id
                appState.selectedSection = .harnesses
                if item.detected && !item.connected {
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
                                        highlighted: highlighted, showReturn: highlighted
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
        guard selectableIndices.contains(selectedIndex) else { return }
        actions[selectedIndex].run()
    }

    private func matches(_ text: String) -> Bool {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return q.isEmpty || text.lowercased().contains(q)
    }

    private func paletteRow(
        symbol: String, title: String, subtitle: String,
        highlighted: Bool, showReturn: Bool, action: @escaping () -> Void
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
    }
}
