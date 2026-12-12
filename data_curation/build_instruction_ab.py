"""Construct two paired instruction SFT inputs from the local Tulu-3 audit.
Standard library only. Does not train, call APIs, or change original data.
Run from dataset/: python build_instruction_ab.py
"""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

PERSONA = 'ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980'
ROBOTS = 'ai2-adapt-dev/no_robots_converted'
PASS = 'passed_checked_constraints'
UNKNOWN = {'unknown_no_rule', 'unknown_scoped_rule'}
STATUSES = UNKNOWN | {PASS, 'flagged', 'review_needed'}


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f'Unexpected blank line: {path}:{number}')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'Expected object: {path}:{number}')
            yield row


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def clean(text):
    return unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip()


def convert(row, source):
    ms = row.get('messages')
    if row.get('split', 'train') != 'train' or not isinstance(ms, list) or not all(isinstance(m, dict) for m in ms):
        return None
    if [m.get('role') for m in ms] not in (['user', 'assistant'], ['system', 'user', 'assistant']):
        return None
    if not all(isinstance(m.get('content'), str) and m['content'].strip() for m in ms):
        return None
    rid = row.get('id')
    if not isinstance(rid, str) or not rid:
        raise ValueError(f'Missing ID in {source}')
    out = {'id': rid, 'subset': source, 'split': 'train',
           'messages': [{'role': m['role'], 'content': clean(m['content'])} for m in ms]}
    if row.get('source_file') is not None:
        out['source_file'] = row['source_file']
    return out


def key(row):
    return normalize(next(m['content'] for m in row['messages'] if m['role'] == 'user'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_rows(path, values):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False) + '\n')


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def take(pool, count, used_keys, used_ids):
    """Take unique prompts from an already randomized iterable; update accumulators."""
    if count == 0:
        return []
    result = []
    for row in pool:
        k, rid = key(row), row['id']
        if k in used_keys or rid in used_ids:
            continue
        used_keys.add(k)
        used_ids.add(rid)
        result.append(row)
        if len(result) == count:
            return result
    raise ValueError(f'Quota {count} cannot be filled: only {len(result)} eligible unique prompts.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('instruction_clean.jsonl'))
    p.add_argument('--audit', type=Path, default=Path('persona_if_full_v3_audit.jsonl'))
    p.add_argument('--candidates', type=Path, default=Path('persona_if_full_candidates.jsonl'))
    p.add_argument('--output-dir', type=Path, default=Path('instruction_experiment'))
    p.add_argument('--per-source', type=int, default=1000, help='No Robots and Persona IF count per group, each')
    p.add_argument('--pass-fraction', type=float, default=.7, help='Fraction of Persona IF in B with PASS status')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--revision', help='Verified original Tulu dataset revision, if known; never guessed')
    a = p.parse_args()
    n = a.per_source
    if n < 1 or not 0 < a.pass_fraction < 1:
        p.error('--per-source must be positive and --pass-fraction must be between 0 and 1.')
    n_pass = round(n*a.pass_fraction)
    if not 0 < n_pass < n:
        p.error('Both B strata need at least one sample.')
    if a.output_dir.exists():
        raise FileExistsError(f'{a.output_dir} exists; use a new --output-dir.')

    audit = {}
    for i, r in enumerate(rows(a.audit), 1):
        rid = r.get('id')
        if (r.get('source') != PERSONA or r.get('line') != i or r.get('status') not in STATUSES
                or not isinstance(rid, str) or not rid or rid in audit):
            raise ValueError(f'Invalid/duplicate audit at row {i}; expected original V3 complete Persona audit.')
        audit[rid] = r
    flagged = set()
    for r in rows(a.candidates):
        rid = r.get('id')
        if not isinstance(rid, str) or rid in flagged or rid not in audit or r != audit[rid] or r['status'] != 'flagged':
            raise ValueError(f'Candidate not identical to a flagged V3 audit record: {rid}')
        flagged.add(rid)

    stats = Counter()
    robots, persona = [], []
    matched = set()
    for row in rows(a.input):
        src = row.get('source')
        if src not in (PERSONA, ROBOTS):
            continue
        v = convert(row, src)
        if src == PERSONA:
            stats['persona_seen'] += 1
            rid = row.get('id')
            if rid not in audit or rid in matched or audit[rid]['line'] != stats['persona_seen']:
                raise ValueError(f'Persona source/audit mismatch at original Persona row {stats["persona_seen"]}: {rid}')
            matched.add(rid)
            if rid in flagged:
                stats['persona_provisional_excluded'] += 1
                continue
            if v is None:
                stats['persona_structure_rejected'] += 1
            else:
                persona.append(v)
        else:
            stats['robots_seen'] += 1
            if v is None:
                stats['robots_structure_rejected'] += 1
            else:
                robots.append(v)
    if matched != set(audit):
        raise ValueError(f'Audit/source mismatch: {len(set(audit)-matched)} audit IDs missing.')
    rng = random.Random(a.seed)
    rng.shuffle(robots)
    rng.shuffle(persona)
    shared = take(robots, n, set(), set())
    root_keys = {key(r) for r in shared}
    root_ids = {r['id'] for r in shared}
    group_a = take(persona, n, set(root_keys), set(root_ids))

    # Reuse A examples where their status fits B's quota, to limit changes unrelated to selection.
    # A retains non-conservative flagged samples; B excludes all flagged and review_needed.
    # Pass and unknown pools use independently reproducible randomized order from the same source.
    keys, ids = set(root_keys), set(root_ids)
    a_ids = {r['id'] for r in group_a}
    others = [r for r in persona if r['id'] not in a_ids]
    candidates = group_a + others
    status = lambda r: audit[r['id']]['status']
    b_pass = take((r for r in candidates if status(r) == PASS), n_pass, keys, ids)
    b_unknown = take((r for r in candidates if status(r) in UNKNOWN), n-n_pass, keys, ids)
    group_b = b_pass + b_unknown
    output_a = shared + group_a
    output_b = shared + group_b
    rng.shuffle(output_a)
    rng.shuffle(output_b)
    for group in (output_a, output_b):
        assert len(group) == 2*n == len({r['id'] for r in group}) == len({key(r) for r in group})
    assert len(b_pass) == n_pass
    assert not ({r['id'] for r in group_a+group_b} & flagged)
    assert all(status(r) in UNKNOWN | {PASS} for r in group_b)

    a.output_dir.mkdir(parents=True)
    common = {'seed': a.seed, 'per_source': n, 'normalization': 'NFC/LF/strip; NFKC/casefold/whitespace for prompt dedup',
              'dataset_source': 'allenai/tulu-3-sft-mixture', 'revision': a.revision,
              'input_statistics': dict(stats), 'audit_statuses': dict(Counter(r['status'] for r in audit.values())),
              'excluded_provisional_candidate_count': len(flagged), 'audit_sha256': sha(a.audit), 'candidate_sha256': sha(a.candidates)}
    summaries = {}
    for name, output, subset, policy in (
            ('group_a', output_a, group_a, 'Conservative random: remove provisional candidate IDs; retain remaining audit statuses.'),
            ('group_b', output_b, group_b, 'PASS-enriched: remove provisional candidates and all flagged/review_needed; exact PASS quota plus UNKNOWN. Reuse A examples where quotas permit.')):
        directory = a.output_dir/name
        directory.mkdir()
        path = directory/'instruction.jsonl'
        write_rows(path, output)
        entry = {'task':'instruction', 'file':'instruction.jsonl', 'source':'allenai/tulu-3-sft-mixture', 'split':'train'}
        if a.revision:
            entry['revision'] = a.revision
        selection = {'shared_no_robots_ids': [r['id'] for r in shared],
                     'persona': [{'id': r['id'], 'audit_status': status(r)} for r in subset]}
        write_json(directory/'selection.json', selection)
        summary = {'rows': len(output), 'source_counts': dict(Counter(r['subset'] for r in output)),
                   'persona_status_counts': dict(Counter(status(r) for r in subset)),
                   'sha256': sha(path), 'manifest_entry': entry, 'policy': policy}
        write_json(directory/'curation.json', {**common, **summary})
        summaries[name] = summary
    b_ids = {r['id'] for r in group_b}
    config = {**common, 'groups': summaries, 'shared_no_robots': n,
              'shared_persona': len(a_ids & b_ids), 'different_persona_per_group': n-len(a_ids & b_ids),
              'target_persona_pass_fraction_b': a.pass_fraction,
              'training_recommendation': {'base_model':'Qwen/Qwen3.5-9B-Base', 'samples_per_task':2*n,
                  'math_samples':2*n, 'code_samples':2*n, 'total_samples_per_group':6*n,
                  'rank':32,'learning_rate':1e-4,'batch_size':12,'epochs':1,'max_length':4096,'seed':a.seed,
                  'renderer':'role_colon'},
              'limitations': ['Neither group was benchmark-screened or renderer-tokenized here.',
                  'Do not train until preflight confirms exact per-task counts and the same actual No Robots/math/code IDs. The trainer truncates every task to the smallest usable task.',
                  'A/B differ in joint selection policy (PASS enrichment and treatment of flags/review), not just quality; constraint type and length can vary.',
                  'PASS is partial evidence, not complete quality. Candidate exclusion is provisional. No raw records deleted.',
                  'The audit joins use source, row position and IDs, not a hash of original prompt/response; use the unchanged audited input.',
                  'No input or assistant-token matching performed. Compare actual training token counts.',
                  'Dataset revision must come from original download provenance.']}
    write_json(a.output_dir/'experiment_config.json', config)
    print(json.dumps(config, ensure_ascii=False, indent=2))
    print('Saved:', a.output_dir.resolve())
    print('No source data changed. No API calls. Preflight BOTH groups before training.')

if __name__ == '__main__':
    main()
