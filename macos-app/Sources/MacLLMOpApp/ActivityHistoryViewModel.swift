import Foundation
import MacLLMOpCore
import Observation

/// Bridges the in-session `AppState.activityLog` to the app-local persistent
/// activity store. Persisted entries are sanitized before they reach disk.
@Observable
final class ActivityHistoryViewModel {
    private let store: ActivityHistoryStore
    private(set) var entries: [ActivityHistoryEntry] = []

    init(store: ActivityHistoryStore = ActivityHistoryStore()) {
        self.store = store
        self.entries = store.entries
    }

    func sync(from events: [AppActivityEvent]) {
        guard !events.isEmpty else { return }
        var changed = false
        for event in events.reversed() {
            let before = store.entries.count
            let first = store.entries.first?.id
            store.record(
                timestamp: event.timestamp,
                message: event.message,
                detail: event.detail,
                isError: event.isError
            )
            if store.entries.count != before || store.entries.first?.id != first {
                changed = true
            }
        }
        if changed {
            entries = store.entries
        }
    }

    func clear() {
        store.clear()
        entries = []
    }
}
