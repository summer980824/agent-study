import json

from agent_study.tools import get_transaction_summary, load_tool_schema


def test_tool_schema_matches_function_contract():
    schema = load_tool_schema()
    assert schema["name"] == "get_transaction_summary"
    assert set(schema["parameters"]["required"]) == {
        "transaction_id",
        "include_recent_events",
    }


def test_get_transaction_summary_with_events():
    result = get_transaction_summary("TX202612310001", True)
    assert result["found"] is True
    assert result["amount"] == 98000.0
    assert result["currency"] == "CNY"
    assert len(result["recent_events"]) == 3
    json.dumps(result, ensure_ascii=False)


def test_get_transaction_summary_without_events():
    result = get_transaction_summary("TX202612310002", False)
    assert result["found"] is True
    assert result["status"] == "SUCCESS"
    assert "recent_events" not in result


def test_get_transaction_summary_not_found():
    result = get_transaction_summary("TX_NOT_EXIST", True)
    assert result["found"] is False
    assert result["transaction_id"] == "TX_NOT_EXIST"


def test_get_transaction_summary_is_read_only():
    first = get_transaction_summary("TX202612310001", True)
    first["status"] = "SUCCESS"
    first["recent_events"].clear()
    second = get_transaction_summary("TX202612310001", True)
    assert second["status"] == "PENDING_REVIEW"
    assert len(second["recent_events"]) == 3
