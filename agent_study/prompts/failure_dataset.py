import json
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "llm_failure_cases.jsonl"

REQUIRED_FIELDS = ("id", "category", "input")


def load_failure_cases(path: str | Path = DEFAULT_DATA_PATH) -> list[dict[str, Any]]:
    data_path = Path(path)
    cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for lineno, line in enumerate(
        data_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        case = json.loads(line)
        if not isinstance(case, dict):
            raise ValueError(f"{data_path}:{lineno} 不是 JSON 对象")
        missing = [k for k in REQUIRED_FIELDS if k not in case]
        if missing:
            raise ValueError(f"{data_path}:{lineno} 缺少字段 {missing}")
        if case["id"] in seen_ids:
            raise ValueError(f"{data_path}:{lineno} 重复的 id: {case['id']}")
        seen_ids.add(case["id"])
        cases.append(case)

    return cases


def main() -> None:
    cases = load_failure_cases()
    print("Total:", len(cases))
    print("Categories:", Counter(c["category"] for c in cases))

    assert len(cases) > 0
    assert len({c["id"] for c in cases}) == len(cases)


if __name__ == "__main__":
    main()
