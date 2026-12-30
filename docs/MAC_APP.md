# Mac Agent Harness — Native macOS App

`dist/MacAgentHarness.app` is a native SwiftUI + AppKit macOS desktop app backed by a hardened, loopback-only Python control bridge over the verified Phase 1 `harness` engine.

## Quick Build & Launch

```bash
chmod +x scripts/build_mac_app.sh
./scripts/build_mac_app.sh
open dist/MacAgentHarness.app
```

Override the workspace directory if moved:

```bash
MAC_AGENT_HARNESS_WORKSPACE=/path/to/mac-agent-harness open dist/MacAgentHarness.app
```

## One-Click Connectors

| Connector | Protocol | Isolation |
|---|---|---|
| **OpenCode** | `opencode serve` health check + sandboxed runs | Isolated temp `XDG_*` dirs + `sandbox-exec` write containment |
| **Pi Coding Agent** | `pi --mode rpc --no-session` (`get_state` probe + sandboxed runs) | Isolated `PI_CODING_AGENT_DIR` (`0o700`) + `PI_OFFLINE=1` |
| **OpenBot** | Loopback REST (`/v1/agents`, `/messages`) + `openbot-mcp.mjs` | Token read in memory only; never persisted, logged, or returned |
| **Claude Code** | Project-scoped `.mcp.json` stdio config | Automatic backup and restore on Disconnect |
| **Hermes Agent** | App/CLI detection + ACP/MCP config snippet | Isolated MCP stdio snippet |
| **Local Models** | Shipped TensorFold/Splash profiles + loopback `/v1/models` probe | Strictly loopback (`127.0.0.1`, `localhost`, `[::1]`) |

## Security Boundaries

- **Loopback-only bridge:** binds strictly to `127.0.0.1:0` (ephemeral OS-assigned port).
- **Per-launch 256-bit Bearer token:** generated via `SecRandomCopyBytes`, delivered privately via stdin pipe (never CLI args or env vars), checked on every route (including `/api/v1/health`) using `hmac.compare_digest`.
- **DNS-rebinding & CSRF protection:** rejects unexpected `Host` headers and any non-loopback `Origin` headers.
- **Ephemeral URLSession:** zero disk caching of bridge responses; strict ATS (`NSAllowsArbitraryLoads = false`, `NSAllowsLocalNetworking = true`).
- **Keychain storage:** optional user API keys use `kSecAttrAccessibleWhenUnlockedThisDeviceOnly`.
- **Redacted audit trail:** `<state>/security-audit.jsonl` (mode `0o600`), scrubbing `Bearer`, `sk-*`, `api_key`, and runtime secrets.
- **Workspace validation:** refuses symlinks, system directories, home root, credential directories (`.ssh`, `.aws`, `.gnupg`, `.kube`), and overlap with the harness state directory.
- **No orphan processes:** child process groups are reaped cleanly on bridge shutdown and app quit.

## Verified Limits & Honesty Guarantees

- Unmeasured or unrun values remain `null` in the bridge and render as `Unmeasured` or `Not run` — never `0`.
- Concurrency above `1` remains flagged **unverified** unless explicitly proven by a passing coding-capacity replay.
- Optional `--backend pi|opencode` runs both go through `sandbox-exec` write containment and `RequestGateway` token budgets.

## CLI Subcommands

```bash
python3 -B -m harness connectors list
python3 -B -m harness connectors connect opencode
python3 -B -m harness connectors connect-all
python3 -B -m harness bridge --workspace . --state-dir ~/.local/state/mac-agent-harness --token-stdin
```

## Tests

```bash
python3 -B -m unittest tests/test_security.py tests/test_connectors.py tests/test_pi_runtime.py tests/test_mac_bridge.py tests/test_cli_integration.py -v
swift test --package-path macos-app
```
