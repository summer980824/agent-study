import json

import pytest

from agent_study.prompts.failure_dataset import (
    DEFAULT_DATA_PATH,
    load_failure_cases,
)


def write_jsonl(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def case_line(case_id="T001", **extra):
    data = {"id": case_id, "category": "hallucination", "input": "q"}
    data.update(extra)
    return json.dumps(data, ensure_ascii=False)


def test_load_default_cases_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cases = load_failure_cases()

    assert len(cases) > 0
    assert DEFAULT_DATA_PATH.exists()
    ids = [c["id"] for c in cases]
    assert len(set(ids)) == len(ids)
    assert {"id", "category", "input", "context", "expected_behavior"} <= set(cases[0])


def test_load_custom_path_accepts_str_and_skips_blank_lines(tmp_path):
    p = write_jsonl(
        tmp_path / "cases.jsonl",
        ["", "   ", case_line("A1"), "", case_line("A2", category="format_error")],
    )

    cases = load_failure_cases(str(p))

    assert [c["id"] for c in cases] == ["A1", "A2"]
    assert cases[1]["category"] == "format_error"


def test_empty_file_returns_empty_list(tmp_path):
    p = write_jsonl(tmp_path / "empty.jsonl", ["", "  "])

    assert load_failure_cases(p) == []


def test_duplicate_id_rejected_with_line_number(tmp_path):
    p = write_jsonl(
        tmp_path / "dup.jsonl",
        [case_line("DUP"), "", case_line("DUP", input="other")],
    )

    with pytest.raises(ValueError, match=r":3 .*DUP"):
        load_failure_cases(p)


@pytest.mark.parametrize("missing_field", ["id", "category", "input"])
def test_missing_required_field_rejected(tmp_path, missing_field):
    row = json.loads(case_line("M1"))
    del row[missing_field]
    p = write_jsonl(tmp_path / "missing.jsonl", [json.dumps(row)])

    with pytest.raises(ValueError, match=missing_field):
        load_failure_cases(p)


def test_non_object_json_line_rejected(tmp_path):
    p = write_jsonl(tmp_path / "list.jsonl", ["[1, 2, 3]"])

    with pytest.raises(ValueError, match="JSON 对象"):
        load_failure_cases(p)
