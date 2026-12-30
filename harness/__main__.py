"""Command line for the calibrated local coding harness."""
import argparse
import json
import os
from pathlib import Path
import sys
from uuid import uuid4
from datetime import datetime, timezone

from . import controller


def make_parser():
    parser = argparse.ArgumentParser(prog="python3 -m harness",
                                     description="Run small verified tasks with one cached local model at a time.")
    common = argparse.ArgumentParser(add_help=False)
    default_state = os.environ.get("LOCAL_HARNESS_STATE", str(Path.home() / ".local/state/mac-agent-harness"))
    common.add_argument("--state-dir", type=Path, default=Path(default_state))
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", parents=[common], help="build a feature or application from a plain-language goal")
    run.add_argument("goal")
    run.add_argument("--project", type=Path, required=True)
    run.add_argument("--model", choices=["qwen", "inkling"], default="qwen")
    run.add_argument("--backend", choices=["opencode", "pi"], default="opencode",
                     help="coding agent runtime backend (default: opencode)")
    run.add_argument("--run-id", help="optional local run name")
    run.add_argument("--guidance", dest="guidance_note",
                     help="optional short operator note for this run (max 1200 UTF-8 bytes)")
    run.add_argument("--no-coach", dest="coaching", action="store_false",
                     help="disable automatic retry coaching for this run")
    run.set_defaults(coaching=True)
    pdf = sub.add_parser("pdf", parents=[common], help="resume the accepted PDF benchmark as a new isolated run")
    pdf.add_argument("--model", choices=["qwen", "inkling"], default="qwen")
    pdf.add_argument("--run-id")
    resume = sub.add_parser("resume", parents=[common], help="continue a saved run")
    resume.add_argument("run_id")
    resume.add_argument("--milestone", help="target one blocked milestone with fresh guidance")
    resume.add_argument("--guidance", dest="correction_guidance",
                        help="short guidance for the selected milestone (max 1200 UTF-8 bytes)")
    status = sub.add_parser("status", parents=[common])
    status.add_argument("run_id")
    cal = sub.add_parser("calibrate", parents=[common], help="load and measure a cached model")
    cal.add_argument("--model", choices=["qwen", "inkling"], default="qwen")
    cal.add_argument("--refresh", action="store_true")
    verify = sub.add_parser("verify-pdf", parents=[common], help="verify a snapshot with local Gemma and a browser")
    verify.add_argument("snapshot", type=Path)
    learn = sub.add_parser("learn", parents=[common], help="propose and independently replay a harness improvement")
    learn.add_argument("run_id")
    learn.add_argument("--replay-spec", type=Path, required=True, help="operator-owned frozen and held-out replay definition")
    learn.add_argument("--model", choices=["qwen", "inkling"], default="qwen")
    rollback = sub.add_parser("rollback", parents=[common], help="restore the previously verified harness version")
    bridge = sub.add_parser("bridge", parents=[common], help="run the authenticated loopback bridge for the macOS app")
    bridge.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    bridge.add_argument("--token-stdin", action="store_true", help="read a 256-bit bearer token from the first line of stdin")
    connectors = sub.add_parser("connectors", parents=[common], help="inspect or connect local coding agents")
    connectors.add_argument("action", choices=["list", "connect", "test", "disconnect", "connect-all"], default="list", nargs="?")
    connectors.add_argument("connector_id", nargs="?")
    connectors.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    return parser


def main(argv=None):
    args = make_parser().parse_args(argv)
    try:
        if args.command == "bridge":
            from .mac_bridge import run_bridge_cli
            return run_bridge_cli(
                workspace=args.workspace.expanduser().resolve(),
                state_dir=args.state_dir.expanduser().resolve(),
                token_from_stdin=args.token_stdin,
            )
        if args.command == "connectors":
            from .connectors import ConnectorRegistry
            reg = ConnectorRegistry(
                workspace=args.workspace.expanduser().resolve(),
                state_dir=args.state_dir.expanduser().resolve(),
            )
            if args.action == "list":
                result = {"ok": True, "connectors": reg.list_connectors()}
            elif args.action == "connect-all":
                result = reg.connect_all_available()
            elif not args.connector_id:
                raise ValueError(f"connectors {args.action} requires a connector ID")
            elif args.action == "connect":
                result = reg.connect(args.connector_id)
            elif args.action == "test":
                result = reg.test_connector(args.connector_id)
            else:
                result = reg.disconnect(args.connector_id)
            print(json.dumps(result, indent=2, default=str, sort_keys=True))
            return 0 if result.get("ok", True) else 1
        if args.command == "resume":
            if bool(args.milestone) != bool(args.correction_guidance):
                raise ValueError("Guided resume requires both --milestone and --guidance")
            correction = (
                {"milestone": args.milestone, "note": args.correction_guidance}
                if args.milestone is not None
                else None
            )
        else:
            correction = None
        state = args.state_dir.expanduser().resolve()
        if args.command == "status":
            result = controller.status(state, args.run_id)
        elif args.command == "rollback":
            result = controller.rollback_version(state)
        else:
            state.mkdir(parents=True, exist_ok=True)
            with controller.exclusive_runtime(state):
                if args.command == "calibrate":
                    result = controller.calibrate_local(state, args.model, args.refresh)
                elif args.command == "verify-pdf":
                    result = controller.verify_pdf(state, args.snapshot.resolve())
                elif args.command == "learn":
                    result = controller.improve(state, args.run_id, args.model, args.replay_spec)
                elif args.command == "resume":
                    result = controller.execute(state, args.run_id, resume=True,
                                                correction=correction)
                else:
                    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
                    result = controller.execute(state, run_id, request=vars(args))
        print(json.dumps(result, indent=2, default=str, sort_keys=True))
        return 0 if result.get("ok", True) else 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Harness: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Inspect the run with status and continue with resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
