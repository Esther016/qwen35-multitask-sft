"""Summarize V2 Persona-IF checks and export evidence for 5 flagged,
1 review-needed, and 7 unsupported-local-scope examples.

Run this script from the folder containing both:
    persona_if_pilot.jsonl
    persona_if_audit_v2.jsonl

    python analyze_if_audit_v2.py

No downloads, API requests, or modifications to training data.
"""
import json
from collections import Counter
from pathlib import Path

PILOT = Path('persona_if_pilot.jsonl')
AUDIT = Path('persona_if_audit_v2.jsonl')
REPORT = Path('persona_if_review_v2.txt')
STATUS_ORDER = ('flagged', 'review_needed', 'unknown_scoped_rule')


def read_jsonl(path):
    with path.open('r', encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f'{path} line {lineno}: {e}') from e


def write_sample(out, data, original, index, full):
    out.write('\n' + '=' * 82 + '\n')
    out.write(f'[{index}] ID: {data.get("id")}\n')
    out.write(f'STATUS: {data.get("status")}\n')
    out.write(f'SOURCE: {data.get("source")}\n')
    for rule in data.get('checks', []):
        out.write('CHECK: ' + json.dumps(rule, ensure_ascii=False) + '\n')
    for skipped in data.get('skipped_rules', []):
        out.write('SKIPPED: ' + json.dumps(skipped, ensure_ascii=False) + '\n')
    if original is None:
        out.write('Original sample missing from pilot!\n')
        return
    for msg in original.get('messages', []):
        content = str(msg.get('content', ''))
        if not full and len(content) > 1800:
            content = content[:1800] + '\n[PREVIEW TRUNCATED — check original JSONL]'
        out.write(f'\n{str(msg.get("role", "unknown")).upper()}:\n{content}\n')


def main():
    if not PILOT.is_file() or not AUDIT.is_file():
        raise FileNotFoundError(f'Missing {PILOT} or {AUDIT} in {Path.cwd()}')

    originals = {str(item.get('id')): item for item in read_jsonl(PILOT)}
    audits = list(read_jsonl(AUDIT))
    counts = Counter(row.get('status') for row in audits)
    print('Status summary:')
    for status, count in counts.most_common():
        print(f'  {status}: {count}')
    print('\nFailed rules:')
    failed = Counter(
        item.get('type') for row in audits for item in row.get('checks', [])
        if item.get('passed') is False
    )
    for typ, count in failed.most_common():
        print(f'  {typ}: {count}')
    with REPORT.open('w', encoding='utf-8') as out:
        out.write('V2 QUALITY AUDIT — evidence for manual verification\n')
        out.write('Flags are candidate violations only; do not delete data based on this report.\n')
        out.write('Flagged/review-needed responses below are FULL text; scoped-rule examples are previews.\n')
        for status in STATUS_ORDER:
            group = [r for r in audits if r.get('status') == status]
            out.write(f'\n\n########## {status.upper()}: {len(group)} ##########\n')
            for i, record in enumerate(group, 1):
                write_sample(out, record, originals.get(str(record.get('id'))), i,
                             full=(status != 'unknown_scoped_rule'))
    print(f'\nReport written: {REPORT.resolve()}')
    print('Training data unchanged. No API calls.')


if __name__ == '__main__':
    main()
