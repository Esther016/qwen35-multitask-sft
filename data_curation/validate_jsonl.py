import json

file = "instruction_clean.jsonl"

count = 0

with open(file, "r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, 1):
        try:
            data = json.loads(line)

            assert isinstance(data, dict)
            assert data["task"] == "instruction"
            assert isinstance(data["messages"], list)
            assert len(data["messages"]) >= 2

            for msg in data["messages"]:
                assert msg["role"] in ["system", "user", "assistant"]
                assert isinstance(msg["content"], str)
                assert msg["content"].strip()

            count += 1

        except (json.JSONDecodeError, KeyError, AssertionError, TypeError) as e:
            print(f"Invalid data at line {line_num}: {e}")
            raise

print(f"Validation passed! {count} samples checked.")