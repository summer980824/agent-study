import json
from pathlib import Path
from typing import Any

import jsonschema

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


TOOL_DISPATCH = {
    "get_transaction_summary": get_transaction_summary,
}


def execute_tool_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    """Validate a tool call against its JSON Schema and execute the mapped function."""
    function_spec = tool_call.get("function", tool_call)
    name = function_spec["name"]
    raw_args = function_spec["arguments"]
    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

    schema = load_tool_schema()
    if name not in TOOL_DISPATCH or name != schema["name"]:
        raise ValueError(f"Unknown or disallowed tool: {name}")

    jsonschema.validate(instance=args, schema=schema["parameters"])
    return TOOL_DISPATCH[name](**args)
