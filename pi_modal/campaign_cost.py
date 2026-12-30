"""Read Modal's billed compute by the app IDs of a dedicated campaign."""

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re

from harness.records import write_record


_APP_ID = re.compile(r"ap-[A-Za-z0-9]{10,}")


def billing_window(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    if start.utcoffset() != timedelta(0) or end.utcoffset() != timedelta(0) or end < start:
        raise ValueError("Choose an ordered UTC campaign window.")
    start_hour = start.replace(minute=0, second=0, microsecond=0)
    end_hour = end.replace(minute=0, second=0, microsecond=0)
    if end_hour < end:
        end_hour += timedelta(hours=1)
    return start_hour, end_hour


def attributed_cost(rows, app_ids: set[str]) -> dict:
    if not app_ids or any(_APP_ID.fullmatch(app_id) is None for app_id in app_ids):
        raise ValueError("Provide the exact Modal app IDs printed by the campaign launches.")
    totals: dict[str, Decimal] = {}
    for row in rows:
        if row.object_id not in app_ids:
            continue
        try:
            amount = Decimal(row.cost)
        except (InvalidOperation, TypeError) as error:
            raise ValueError("Modal returned an invalid cost for a campaign app.") from error
        if not amount.is_finite() or amount < 0:
            raise ValueError("Modal returned an invalid cost for a campaign app.")
        totals[row.object_id] = totals.get(row.object_id, Decimal(0)) + amount
    return {
        "modal_billed_app_cost_usd": str(sum(totals.values(), Decimal(0))) if totals else None,
        "cost_by_app_usd": {app_id: str(totals[app_id]) for app_id in sorted(totals)},
        "apps_without_visible_billing_rows": sorted(app_ids - totals.keys()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-id", required=True, action="append")
    parser.add_argument("--start", type=datetime.fromisoformat, required=True)
    parser.add_argument("--end", type=datetime.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start, end = billing_window(args.start, args.end)
    closed_through = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    observed_until = min(end, closed_through)
    ready = start < observed_until
    import modal

    app_ids = set(args.app_id)
    rows = modal.Workspace.from_context().billing.report(start=start, end=observed_until, resolution="h") if ready else []
    receipt = {
        **attributed_cost(rows, app_ids),
        "source": "modal_workspace_billing_report",
        "requested_start_utc": args.start.isoformat(),
        "requested_end_utc": args.end.isoformat(),
        "report_start_utc": start.isoformat(),
        "report_end_utc": observed_until.isoformat() if ready else None,
        "requested_interval_closed": closed_through >= end,
    }
    write_record(args.output, receipt)
    print(f"Recorded Modal app billing observations in {args.output}.")


if __name__ == "__main__":
    main()
