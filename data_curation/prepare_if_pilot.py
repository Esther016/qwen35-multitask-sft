import json
import random

INPUT = "instruction_clean.jsonl"
OUTPUT = "persona_if_pilot.jsonl"

SOURCE = "personahub_ifdata_manual_seed_v3"
N = 200
rng = random.Random(42)

samples = []
total = 0

with open(INPUT, encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        if SOURCE not in row.get("source", ""):
            continue

        total += 1

        if len(samples) < N:
            samples.append(row)
        else:
            j = rng.randrange(total)
            if j < N:
                samples[j] = row

with open(OUTPUT, "w", encoding="utf-8") as f:
    for row in samples:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("Total Persona IF samples:", total)
print("Selected for pilot:", len(samples))
print("Saved to:", OUTPUT)