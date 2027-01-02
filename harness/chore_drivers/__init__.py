"""Reusable MacLLMOps Phase 3 chore drivers.

* :mod:`harness.chore_drivers.sandbox` — per-run directory containment,
  macOS ``sandbox-exec`` profiles, owned process-group timeouts, path
  containment, protected-file SHA-256 integrity, and outside-write canaries.
* :mod:`harness.chore_drivers.openbot_delivery` — OpenBot prompt delivery and
  read-only SQLite/event trace extraction with honest telemetry.
"""

from .openbot_delivery import (
    DEFAULT_STALL_TIMEOUT_S,
    OPENBOT_APP,
    OPENBOT_CLI_PATH,
    OPENBOT_DB_PATH,
    OPENBOT_SUPPORT,
    TERMINAL_STATES,
    OpenBotDeliveryAdapter,
    OpenBotDeliveryResult,
    OpenBotTraceSummary,
    parse_openbot_events,
    read_openbot_chat_trace,
)
from .sandbox import (
    RUN_SUBDIRS,
    SANDBOX_EXEC_PATH,
    CanaryProbe,
    RunSandbox,
    SandboxRunResult,
    SandboxSetupError,
    SandboxViolation,
    assert_within_sandbox,
    build_seatbelt_profile,
    is_sensitive_env_name,
    run_sandboxed,
    snapshot_protected,
    verify_protected,
)

__all__ = [
    "RUN_SUBDIRS",
    "SANDBOX_EXEC_PATH",
    "CanaryProbe",
    "RunSandbox",
    "SandboxRunResult",
    "SandboxSetupError",
    "SandboxViolation",
    "assert_within_sandbox",
    "build_seatbelt_profile",
    "is_sensitive_env_name",
    "run_sandboxed",
    "snapshot_protected",
    "verify_protected",
    "DEFAULT_STALL_TIMEOUT_S",
    "OPENBOT_APP",
    "OPENBOT_CLI_PATH",
    "OPENBOT_DB_PATH",
    "OPENBOT_SUPPORT",
    "TERMINAL_STATES",
    "OpenBotDeliveryAdapter",
    "OpenBotDeliveryResult",
    "OpenBotTraceSummary",
    "parse_openbot_events",
    "read_openbot_chat_trace",
]
