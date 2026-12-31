import json
from pathlib import Path
from typing import Any

DATA_PATH = Path(__file__).resolve().parent / "data" / "transactions.json"
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "get_transaction_summary.json"


def load_tool_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def get_transaction_summary(
    transaction_id: str,
    include_recent_events: bool,
) -> dict[str, Any]:
    """Read-only lookup of a transaction for risk analysis, matching get_transaction_summary.json."""
    transactions = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    record = next(
        (item for item in transactions if item["transaction_id"] == transaction_id),
        None,
    )
    if record is None:
        return {
            "found": False,
            "transaction_id": transaction_id,
            "message": f"Transaction {transaction_id} not found.",
        }

    summary = {
        key: value
        for key, value in record.items()
        if key != "recent_events"
    }
    summary["found"] = True
    if include_recent_events:
        summary["recent_events"] = record["recent_events"]
    return summary
