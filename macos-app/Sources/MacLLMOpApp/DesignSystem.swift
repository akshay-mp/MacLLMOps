import AppKit
import SwiftUI

// MARK: - Adaptive Anti-Slop Design Tokens

enum HarnessPalette {
    static let canvas = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.086, green: 0.090, blue: 0.102, alpha: 1.0) // #16171A
            : NSColor(srgbRed: 0.965, green: 0.969, blue: 0.976, alpha: 1.0) // #F6F7F9
    })

    static let surface = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.118, green: 0.125, blue: 0.145, alpha: 1.0) // #1E2025
            : NSColor(srgbRed: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)       // #FFFFFF
    })

    static let surfaceSubtle = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.149, green: 0.157, blue: 0.184, alpha: 1.0) // #26282F
            : NSColor(srgbRed: 0.933, green: 0.941, blue: 0.957, alpha: 1.0) // #EEF0F4
    })

    static let hairline = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 1.0, green: 1.0, blue: 1.0, alpha: 0.09)
            : NSColor(srgbRed: 0.06, green: 0.09, blue: 0.16, alpha: 0.09)
    })

    static let inkPrimary = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.95, green: 0.96, blue: 0.98, alpha: 1.0)
            : NSColor(srgbRed: 0.067, green: 0.094, blue: 0.153, alpha: 1.0) // #111827
    })

    static let inkSecondary = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.64, green: 0.67, blue: 0.73, alpha: 1.0)
            : NSColor(srgbRed: 0.36, green: 0.40, blue: 0.47, alpha: 1.0)
    })

    static let accentBlue = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.231, green: 0.510, blue: 0.965, alpha: 1.0) // #3B82F6
            : NSColor(srgbRed: 0.114, green: 0.306, blue: 0.847, alpha: 1.0) // #1D4ED8 (AA ≥ 4.5:1 on white)
    })

    /// Accent used as a FILL under white text (primary buttons, selected chips).
    /// Dark: #2563EB keeps ≥ 4.5:1 against white label text; light: same as accentBlue.
    static let accentFill = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.145, green: 0.388, blue: 0.922, alpha: 1.0) // #2563EB (white text AA ≥ 4.5:1)
            : NSColor(srgbRed: 0.114, green: 0.306, blue: 0.847, alpha: 1.0) // #1D4ED8 (white text AA ≥ 4.5:1)
    })

    /// Accent used for accent-colored TEXT / icons on dark or tinted surfaces.
    /// Dark: #60A5FA reads ≥ 4.5:1 on canvas/surface; light: same as accentBlue.
    static let accentText = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.376, green: 0.647, blue: 0.980, alpha: 1.0) // #60A5FA (AA ≥ 4.5:1 on dark surfaces)
            : NSColor(srgbRed: 0.114, green: 0.306, blue: 0.847, alpha: 1.0) // #1D4ED8 (AA ≥ 4.5:1 on white)
    })

    static let statusVerified = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.196, green: 0.780, blue: 0.349, alpha: 1.0)
            : NSColor(srgbRed: 0.063, green: 0.392, blue: 0.204, alpha: 1.0) // #106434 (AA ≥ 4.5:1 on light pill tint)
    })

    static let statusWarning = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.961, green: 0.620, blue: 0.043, alpha: 1.0)
            : NSColor(srgbRed: 0.588, green: 0.271, blue: 0.039, alpha: 1.0) // #96450A (AA ≥ 4.5:1 on light pill tint)
    })

    static let statusDanger = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.973, green: 0.443, blue: 0.443, alpha: 1.0) // #F87171 (AA ≥ 4.5:1 on dark pill tint)
            : NSColor(srgbRed: 0.706, green: 0.137, blue: 0.094, alpha: 1.0) // #B42318 (AA ≥ 4.5:1 on light pill tint)
    })
}

enum LayoutMetrics {
    static let compactWidth: CGFloat = 680
}

enum HarnessMotion {
    static let settle = Animation.spring(response: 0.28, dampingFraction: 0.84)
    static let crisp = Animation.easeOut(duration: 0.16)
}

// MARK: - Reusable Precision Components

struct SurfacePanel<Content: View>: View {
    var padding: CGFloat = 14
    @ViewBuilder let content: Content

    var body: some View {
        content
            .padding(padding)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(HarnessPalette.surface)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(HarnessPalette.hairline, lineWidth: 1)
            )
    }
}

struct StatusPill: View {
    enum Tone {
        case verified, warning, danger, neutral, accent
    }

    let label: String
    let tone: Tone
    var showDot: Bool = true

    /// Tint colour; also drives the 11–12% capsule background.
    private var color: Color {
        switch tone {
        case .verified: HarnessPalette.statusVerified
        case .warning: HarnessPalette.statusWarning
        case .danger: HarnessPalette.statusDanger
        case .accent: HarnessPalette.accentBlue
        case .neutral: HarnessPalette.inkSecondary
        }
    }

    /// Ink for the label (and dot). Accent text uses the lighter/darker `accentText` token
    /// so it passes contrast on its tinted background, while the tint itself stays `accentBlue`.
    private var ink: Color {
        switch tone {
        case .accent: HarnessPalette.accentText
        case .neutral: Self.neutralPillInk
        default: color
        }
    }

    private static let neutralPillInk = Color(nsColor: NSColor(name: nil) { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.72, green: 0.75, blue: 0.81, alpha: 1.0)
            : NSColor(srgbRed: 0.24, green: 0.28, blue: 0.34, alpha: 1.0)
    })

    var body: some View {
        HStack(spacing: 4) {
            if tone == .warning {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 8, weight: .bold))
                    .foregroundStyle(color)
            } else if tone == .danger {
                Image(systemName: "xmark.octagon.fill")
                    .font(.system(size: 8, weight: .bold))
                    .foregroundStyle(color)
            } else if showDot {
                Circle()
                    .fill(ink)
                    .frame(width: 6, height: 6)
            }
            Text(label)
                .font(.caption.weight(.medium))
                .foregroundStyle(ink)
                .lineLimit(1)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(
            Capsule(style: .continuous)
                .fill(color.opacity(tone == .neutral ? 0.11 : 0.12))
        )
        .fixedSize(horizontal: true, vertical: false)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Status: \(label)")
        .accessibilityAddTraits(.isStaticText)
    }

    static func forStatus(_ status: String) -> StatusPill {
        switch status {
        case "connected", "completed", "accepted", "ok", "verified":
            return StatusPill(label: labelFor(status), tone: .verified)
        case "detected", "configured":
            return StatusPill(label: labelFor(status), tone: .accent)
        case "running", "cancelling", "downloading":
            return StatusPill(label: labelFor(status), tone: .accent)
        case "permission_required", "busy", "blocked", "applied_unverified":
            return StatusPill(label: labelFor(status), tone: .warning)
        case "failed", "denied", "error":
            return StatusPill(label: labelFor(status), tone: .danger)
        case "not_installed":
            return StatusPill(label: "Missing", tone: .neutral, showDot: false)
        default:
            return StatusPill(label: labelFor(status), tone: .neutral)
        }
    }

    private static func labelFor(_ status: String) -> String {
        switch status {
        case "connected": "Connected"
        case "verified": "Verified"
        case "detected": "Ready"
        case "configured": "Configured"
        case "applied_unverified": "Saved (Unverified)"
        case "downloading": "Downloading"
        case "completed": "Completed"
        case "accepted": "Accepted"
        case "ok": "OK"
        case "running": "Running"
        case "cancelling": "Stopping"
        case "permission_required": "Permission"
        case "busy": "Busy"
        case "blocked": "Blocked"
        case "failed": "Failed"
        case "denied": "Denied"
        case "cancelled": "Cancelled"
        case "pending": "Pending"
        default: status.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }
}

struct HonestMetricCell: View {
    let label: String
    let value: String
    var detail: String? = nil
    var emphasizeWarning: Bool = false
    var isMuted: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(label)
                .font(.caption)
                .foregroundStyle(HarnessPalette.inkSecondary)
                .lineLimit(1)
            Text(value)
                .font(.system(.title3, design: .default).weight(.semibold).monospacedDigit())
                .foregroundStyle(
                    isMuted || value == "Unmeasured" || value == "Not run"
                        ? HarnessPalette.inkSecondary
                        : (emphasizeWarning ? HarnessPalette.statusWarning : HarnessPalette.inkPrimary)
                )
                .lineLimit(1)
                .minimumScaleFactor(0.8)
            if let detail, !detail.isEmpty {
                Text(detail)
                    .font(.caption2)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct ConnectorIconBadge: View {
    let connectorId: String
    var size: CGFloat = 28

    var body: some View {
        Image(systemName: connectorIconName(connectorId))
            .font(.system(size: size * 0.46, weight: .medium))
            .foregroundStyle(HarnessPalette.inkPrimary)
            .frame(width: size, height: size)
            .background(
                RoundedRectangle(cornerRadius: size * 0.25, style: .continuous)
                    .fill(HarnessPalette.surfaceSubtle)
            )
            .overlay(
                RoundedRectangle(cornerRadius: size * 0.25, style: .continuous)
                    .strokeBorder(HarnessPalette.hairline, lineWidth: 1)
            )
    }
}

struct PrimaryActionButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.isFocused) private var isFocused
    var compact: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(compact ? .caption.weight(.semibold) : .callout.weight(.semibold))
            .foregroundStyle(isEnabled ? Color.white : HarnessPalette.inkSecondary)
            .padding(.horizontal, compact ? 11 : 14)
            .padding(.vertical, compact ? 5 : 7)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(
                        isEnabled
                            ? HarnessPalette.accentFill.opacity(configuration.isPressed ? 0.82 : 1.0)
                            : HarnessPalette.surfaceSubtle
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(
                        isEnabled ? Color.black.opacity(0.08) : HarnessPalette.hairline,
                        lineWidth: 1
                    )
            )
            .overlay {
                if isFocused && isEnabled {
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .strokeBorder(HarnessPalette.accentText, lineWidth: 2)
                        .padding(-2)
                }
            }
            .fixedSize(horizontal: true, vertical: false)
    }
}

/// Quiet secondary action with the same geometry and focus treatment as the
/// primary button, so action hierarchy stays consistent across tabs.
struct SecondaryActionButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.isFocused) private var isFocused
    var compact: Bool = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(compact ? .caption.weight(.medium) : .callout.weight(.medium))
            .foregroundStyle(isEnabled ? HarnessPalette.inkPrimary : HarnessPalette.inkSecondary)
            .padding(.horizontal, compact ? 10 : 13)
            .padding(.vertical, compact ? 5 : 7)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(HarnessPalette.surfaceSubtle.opacity(configuration.isPressed ? 0.7 : 1.0))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .strokeBorder(HarnessPalette.hairline, lineWidth: 1)
            )
            .overlay {
                if isFocused && isEnabled {
                    RoundedRectangle(cornerRadius: 9, style: .continuous)
                        .strokeBorder(HarnessPalette.accentText, lineWidth: 2)
                        .padding(-2)
                }
            }
            .fixedSize(horizontal: true, vertical: false)
    }
}

/// Actionable empty state used when a view has no data yet or no selection.
struct EmptyStateCard: View {
    let icon: String
    let title: String
    let message: String
    var primaryTitle: String? = nil
    var primaryAction: (() -> Void)? = nil
    var secondaryTitle: String? = nil
    var secondaryAction: (() -> Void)? = nil
    var compact: Bool = false

    var body: some View {
        SurfacePanel(padding: compact ? 16 : 20) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: icon)
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(HarnessPalette.accentText)
                    Text(title)
                        .font(.headline)
                        .foregroundStyle(HarnessPalette.inkPrimary)
                }
                Text(message)
                    .font(.callout)
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                if primaryTitle != nil || secondaryTitle != nil {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) { actionButtons }
                        VStack(alignment: .leading, spacing: 8) { actionButtons }
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    @ViewBuilder
    private var actionButtons: some View {
        if let primaryTitle, let primaryAction {
            Button(primaryTitle, action: primaryAction)
                .buttonStyle(PrimaryActionButtonStyle(compact: compact))
        }
        if let secondaryTitle, let secondaryAction {
            Button(secondaryTitle, action: secondaryAction)
                .buttonStyle(SecondaryActionButtonStyle(compact: compact))
        }
    }
}

/// Collapsible technical payload so raw errors, paths and identifiers do not
/// dominate primary views while staying available for support and debugging.
struct TechnicalDetailsDisclosure: View {
    var title: String = "Technical details"
    let text: String
    @State private var expanded = false

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 8) {
                Text(text)
                    .font(.caption.monospaced())
                    .foregroundStyle(HarnessPalette.inkSecondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Copy details") {
                    copyToClipboard(text)
                }
                .buttonStyle(SecondaryActionButtonStyle(compact: true))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.top, 6)
        } label: {
            Text(title)
                .font(.caption.weight(.medium))
                .foregroundStyle(HarnessPalette.inkSecondary)
        }
    }
}

struct SelectionChipStyle: ButtonStyle {
    let selected: Bool

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.caption.weight(.medium))
            .foregroundStyle(selected ? Color.white : HarnessPalette.inkPrimary)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(
                Capsule(style: .continuous)
                    .fill(
                        selected
                            ? HarnessPalette.accentFill.opacity(configuration.isPressed ? 0.82 : 1.0)
                            : HarnessPalette.surfaceSubtle.opacity(configuration.isPressed ? 0.7 : 1.0)
                    )
            )
            .overlay(
                Capsule(style: .continuous)
                    .strokeBorder(selected ? Color.clear : HarnessPalette.hairline, lineWidth: 1)
            )
            .fixedSize(horizontal: true, vertical: false)
    }
}

extension View {
    func copyToClipboard(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }
}

func connectorIconName(_ id: String) -> String {
    switch id {
    case "opencode": "terminal"
    case "pi": "chevron.left.forwardslash.chevron.right"
    case "openbot": "bolt.horizontal.circle"
    case "claude": "sparkles"
    case "hermes": "arrow.triangle.branch"
    case "local-models": "cpu"
    default: "puzzlepiece.extension"
    }
}
