
import json
import random
from collections import defaultdict

INPUT = "instruction_clean_basic.jsonl"
OUTPUT = "source_samples.txt"
K = 3
rng = random.Random(42)

counts = defaultdict(int)
samples = defaultdict(list)

with open(INPUT, encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        source = row["source"]

        counts[source] += 1
        n = counts[source]

        # Reservoir sampling within each source
        if len(samples[source]) < K:
            samples[source].append(row)
        else:
            j = rng.randrange(n)
            if j < K:
                samples[source][j] = row

with open(OUTPUT, "w", encoding="utf-8") as f:
    for source, rows in sorted(
        samples.items(),
        key=lambda x: counts[x[0]],
        reverse=True
    ):
        f.write(f"\n{'=' * 65}\n")
        f.write(f"{source} | {counts[source]} samples\n")

        for i, row in enumerate(rows, 1):
            f.write(f"\n--- Sample {i} ---\n")

            for msg in row["messages"]:
                text = msg["content"]
                f.write(
                    f"{msg['role']}: {text[:1000]}\n"
                )

print(f"Saved {sum(map(len, samples.values()))} samples")
print(f"Output: {OUTPUT}")
