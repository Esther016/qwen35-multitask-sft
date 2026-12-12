"""Independent Persona IF holdout, excluding development IDs and conversations."""
import argparse
import hashlib
import json
import random
from pathlib import Path

SOURCE = 'ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980'

def digest(row):
    messages = [(m['role'], m['content'].strip()) for m in row['messages']]
    payload = json.dumps(messages, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()

def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=Path('instruction_clean.jsonl'))
    ap.add_argument('--exclude', type=Path, default=Path('persona_if_pilot.jsonl'))
    ap.add_argument('--output', type=Path, default=Path('persona_if_holdout.jsonl'))
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261120)
    args = ap.parse_args()
    if args.n < 1:
        ap.error('--n must be positive')
    if args.output.resolve() in (args.input.resolve(), args.exclude.resolve()):
        ap.error('Output must not overwrite original data')
    if args.output.exists():
        raise FileExistsError(f'{args.output} already exists; keep the original holdout or choose a new output name')
    dev = list(rows(args.exclude))
    if not dev or any(r.get('source') != SOURCE for r in dev):
        raise ValueError('Expected a nonempty Persona IF development set')
    ids = {r['id'] for r in dev if r.get('id') is not None}
    hashes = {digest(r) for r in dev}
    rng = random.Random(args.seed)
    selected = []
    total = excluded = eligible = 0
    for row in rows(args.input):
        if row.get('source') != SOURCE:
            continue
        total += 1
        if (row.get('id') is not None and row['id'] in ids) or digest(row) in hashes:
            excluded += 1
            continue
        eligible += 1
        if len(selected) < args.n:
            selected.append(row)
        else:
            j = rng.randrange(eligible)
            if j < args.n:
                selected[j] = row
    if eligible < args.n:
        raise ValueError(f'Only {eligible} eligible rows for requested {args.n}')
    if excluded < len(dev):
        raise ValueError('Some development rows may be absent from input; check paths before validation')
    assert not any((r.get('id') is not None and r['id'] in ids) or digest(r) in hashes for r in selected)
    with args.output.open('x', encoding='utf-8') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'Total Persona IF: {total}')
    print(f'Development rows: {len(dev)}')
    print(f'Excluded by ID or exact conversation: {excluded}')
    print(f'Eligible: {eligible}')
    print(f'Holdout: {len(selected)} (seed={args.seed})')
    print('Development/holdout ID or exact conversation overlap: 0')
    print(f'Saved: {args.output.resolve()}')
    print('Original data unchanged. No API calls.')

if __name__ == '__main__':
    main()
