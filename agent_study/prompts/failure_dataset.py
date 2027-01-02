import json
from collections import Counter
from pathlib import Path

path = Path(
    "agent_study/prompts/data/llm_failure_cases.jsonl"
)

cases = [
    json.loads(line)
    for line in path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

print("Total:", len(cases))
print("Categories:", Counter(c["category"] for c in cases))

assert len(cases) == 6
assert len({c["id"] for c in cases}) == 6