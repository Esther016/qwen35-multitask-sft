
from datasets import load_dataset
from collections import Counter
import hashlib
import json
import re

# ===== Configuration =====

DATASET = "allenai/tulu-3-sft-mixture"
OUTPUT = "instruction_clean.jsonl"

LIMIT = None  # First test; set to None for full cleaning

# Exclude clearly math/code-specific sources
# EXCLUDE_PATTERN = re.compile(
#     r"persona.*(math|gsm|python|algebra)|"
#     r"numina|evol.?codealpaca",
#     re.IGNORECASE
# )

# ===== Load training data =====

ds = load_dataset(
    DATASET,
    split="train",
    streaming=True
)

stats = Counter()
sources = Counter()
seen = set()


def valid_messages(messages):
    if not isinstance(messages, list) or len(messages) < 2:
        return False

    roles = []
    for m in messages:
        if not isinstance(m, dict):
            return False

        role = m.get("role")
        content = m.get("content")

        if role not in ("system", "user", "assistant"):
            return False
        if not isinstance(content, str) or not content.strip():
            return False

        roles.append(role)

    # Optional initial system message
    if roles[0] == "system":
        roles = roles[1:]

    # Require user -> assistant alternation
    return (
        len(roles) >= 2
        and len(roles) % 2 == 0
        and all(
            role == ("user" if i % 2 == 0 else "assistant")
            for i, role in enumerate(roles)
        )
    )


with open(OUTPUT, "w", encoding="utf-8") as f:
    for row in ds:
        stats["total"] += 1

        source = row.get("source", "")
        messages = row.get("messages")

        # if EXCLUDE_PATTERN.search(source):
        #     stats["excluded_source"] += 1
        #     continue

        if not valid_messages(messages):
            stats["invalid_messages"] += 1
            continue

        # Deduplicate by conversation content
        key = json.dumps(
            [
                (m["role"], m["content"].strip())
                for m in messages
            ],
            ensure_ascii=False
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()

        if digest in seen:
            stats["duplicate"] += 1
            continue

        seen.add(digest)

        cleaned = {
            "id": row.get("id"),
            "task": "instruction",
            "source": source,
            "messages": messages
        }

        f.write(json.dumps(cleaned, ensure_ascii=False) + "\n")

        stats["retained"] += 1
        sources[source] += 1

        if LIMIT is not None and stats["retained"] >= LIMIT:
            break

print("Filtering results:")
print(json.dumps(dict(stats), indent=2))
print("\nTop sources:")
for source, count in sources.most_common(20):
    print(f"{count:>7}  {source}")
