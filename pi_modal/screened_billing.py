"""Reconcile exact round-three App lifetimes with closed-hour Modal usage.

Run ``python -m pi_modal.screened_billing --stages stages.json --output billing.json``
in the Modal environment. Map each launched phase (screen, train, evaluate,
calibration or reserve) to its exclusive ``app_ids``, ``started_at`` and
``ended_at`` (UTC).
Include every serving, preflight, controller and worker App, including failed
launches. Omit unlaunched phases. Re-running replaces the observation without
adding the previous snapshot to spend.
"""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import subprocess
import sys

from harness.records import read_record, write_record
from .campaign_cost import attributed_cost, billing_window


CAPS = {"screen": 15, "train": 45, "evaluate": 18, "reserve": 22, "calibration": 10}


def _time(value):
    when = datetime.fromisoformat(value)
    if when.utcoffset() is None:
        raise ValueError("All event and provider timestamps must have a timezone")
    return when.astimezone(timezone.utc)


def reconcile(stages, listed_apps, report, observed_at):
    """Resolve each phase once. Absence from a provider listing is unknown."""
    if not stages or not set(stages) <= CAPS.keys():
        raise ValueError("Supply one or more known phases with dedicated App IDs")
    seen = set()
    for phase, spec in stages.items():
        ids = spec["app_ids"]
        if not isinstance(ids, list) or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError("Each dedicated App ID must appear exactly once in this ledger")
        attributed_cost((), set(ids))  # Validate IDs even when the billing interval is open.
        seen.update(ids)
        start, end = _time(spec["started_at"]), _time(spec["ended_at"])
        if not start <= end <= observed_at:
            raise ValueError(f"Event bounds for {phase} must be ordered and observed")

    # Modal's CLI changed its JSON column names from display names to snake_case.
    normalized = ({key.lower().replace(" ", "_"): value for key, value in row.items()}
                  for row in listed_apps)
    apps = {row["app_id"]: row for row in normalized if row["app_id"] in seen}
    closed_hour = observed_at.replace(minute=0, second=0, microsecond=0)
    phases = {}
    amounts = []
    for phase, spec in stages.items():
        ids = set(spec["app_ids"])
        start, end = _time(spec["started_at"]), _time(spec["ended_at"])
        observations = {}
        for app_id in sorted(ids):
            row = apps.get(app_id)
            if row is None:
                observations[app_id] = {"status": "absent_from_listing"}
                continue
            created = _time(row["created_at"])
            stopped = _time(row["stopped_at"]) if row.get("stopped_at") else None
            # CLI timestamps are truncated to seconds. A genuinely earlier App
            # may have unrelated usage in the first hour's aggregate row.
            if created < _time(spec["started_at"]) - timedelta(seconds=1):
                raise ValueError(f"App {app_id} predates the {phase} launch. Verify its exclusive lifetime.")
            start = min(start, created)
            if stopped is not None:
                end = max(end, stopped)
            complete = (row["state"] == "stopped" and str(row["tasks"]) == "0"
                        and stopped is not None and created <= stopped <= observed_at)
            observations[app_id] = {"state": row["state"], "tasks": row["tasks"],
                                    "created_at": created.isoformat(),
                                    "stopped_at": stopped.isoformat() if stopped else None,
                                    "status": "stopped_zero_tasks" if complete else "shutdown_unconfirmed"}

        all_stopped = all(row["status"] == "stopped_zero_tasks" for row in observations.values())
        start_hour, end_hour = billing_window(start, end if all_stopped else observed_at)
        until = min(end_hour, closed_hour)
        rows = report(start=start_hour, end=until, resolution="h") if start_hour < until else ()
        costs = attributed_cost(rows, ids)
        complete = (all_stopped and until == end_hour and not costs["apps_without_visible_billing_rows"])
        observed = costs["modal_billed_app_cost_usd"]
        within = None
        if observed is not None:
            amount = Decimal(observed)
            amounts.append(amount)
            if complete or amount > CAPS[phase]:
                within = amount <= CAPS[phase]
        phases[phase] = {**costs, "phase_cap_usd": CAPS[phase],
                         "shutdown": observations, "all_stopped_zero_tasks": all_stopped,
                         "events": {"started_at": spec["started_at"], "ended_at": spec["ended_at"]},
                         "billing_start_utc": start_hour.isoformat(),
                         "billing_observed_until_utc": until.isoformat() if start_hour < until else None,
                         "required_billing_end_utc": end_hour.isoformat() if all_stopped else None,
                         "closed_interval_with_all_app_ids": complete,
                         "app_compute_within_phase_cap": within}

    return {"schema_version": 1, "observed_at": observed_at.isoformat(),
            "source": "modal_workspace_billing_report", "shutdown_source": "modal app list --json",
            "stages": phases, "observed_app_cost_usd": str(sum(amounts)) if amounts else None,
            "all_submitted_app_costs_observed": all(v["closed_interval_with_all_app_ids"] for v in phases.values()),
            "all_resource_actual_cost_usd": None, "per_episode_allocation": None,
            "scope": "Metered rows attributed to the listed exclusive Apps. Other objects, shared Volume charges and invoice adjustments are outside this sum. Provider collection may lag a closed hour."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    import modal

    stages = read_record(args.stages)
    listed = subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"],
                                     text=True, timeout=60)
    observation = reconcile(stages, json.loads(listed), modal.Workspace.from_context().billing.report,
                            datetime.now(timezone.utc))
    write_record(args.output, observation)
    print(f"{args.output}: observed exclusive App cost USD {observation['observed_app_cost_usd']}")


if __name__ == "__main__":
    main()
