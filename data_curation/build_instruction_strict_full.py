"""Build the full eligible Strict instruction pool AND a maximal 50:50/70:30 selection.
Place beside build_instruction_ab.py. Default: screen public benchmark prompts for exclusion only.
No model calls, no synthetic data, no changes to original datasets.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from build_instruction_ab import (PERSONA, ROBOTS, PASS, UNKNOWN, STATUSES,
                                  rows, convert, key, normalize, sha, write_rows, write_json)

# Copied from the team's training notebook, including pinned dataset revisions.
BENCHMARKS = (
    ('google/IFEval', 'default', '966cd89545d6b6acfd7638bc708b98261ca58e84', 'prompt'),
    ('HuggingFaceH4/MATH-500', 'default', '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be', 'problem'),
    ('google-research-datasets/mbpp', 'full', '4bb6404fdc6cacfda99d4ac4205087b89d32030c', 'text'),
    ('google-research-datasets/mbpp', 'sanitized', '4bb6404fdc6cacfda99d4ac4205087b89d32030c', 'prompt'),
)


def load_screen():
    from datasets import load_dataset
    prompts, meta = set(), []
    for repo, config, revision, field in BENCHMARKS:
        data = load_dataset(repo, config, revision=revision)
        counts = {name: len(split) for name, split in data.items()}
        if not counts or not all(counts.values()):
            raise ValueError(f'Incomplete benchmark data: {repo}/{config}')
        for split in data.values():
            for text in split[field]:
                if not isinstance(text, str) or not normalize(text):
                    raise ValueError(f'Invalid benchmark prompt: {repo}/{config}')
                prompts.add(normalize(text))
        meta.append(dict(source=repo, config=config, revision=revision, rows=counts))
    if not prompts:
        raise ValueError('Empty benchmark exclusion set')
    # Same normalized full-prompt substring check as the team trainer.
    return re.compile('|'.join(re.escape(t) for t in sorted(prompts))), meta, len(prompts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('instruction_clean.jsonl'))
    p.add_argument('--audit', type=Path, default=Path('persona_if_full_v3_audit.jsonl'))
    p.add_argument('--candidates', type=Path, default=Path('persona_if_full_candidates.jsonl'))
    p.add_argument('--output-dir', type=Path, default=Path('instruction_strict_full'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--revision', help='Actual original Tulu-3 dataset revision, if verified')
    p.add_argument('--skip-benchmark-screen', action='store_true', help='Offline build only; not ready to train until team preflight screens it')
    a = p.parse_args()
    if a.output_dir.exists():
        raise FileExistsError(f'{a.output_dir} already exists. Choose a new --output-dir.')
    audit = {}
    for i, r in enumerate(rows(a.audit), 1):
        rid = r.get('id')
        if (not isinstance(rid, str) or not rid or rid in audit or r.get('line') != i
                or r.get('source') != PERSONA or r.get('status') not in STATUSES):
            raise ValueError(f'Invalid audit row {i}')
        audit[rid] = r
    if not audit:
        raise ValueError('Empty audit')
    excluded = set()
    for r in rows(a.candidates):
        rid = r.get('id')
        if rid in excluded or rid not in audit or r != audit[rid] or r['status'] != 'flagged':
            raise ValueError(f'Invalid provisional candidate: {rid}')
        excluded.add(rid)
    screen, benchmark_meta, num_prompts = (None, [], 0) if a.skip_benchmark_screen else load_screen()
    print('Benchmark screening:', 'SKIPPED — preflight required' if screen is None else f'{num_prompts} exclusion prompts (not training data)', flush=True)
    stats = Counter()
    pools = {'robots': [], 'pass': [], 'unknown': []}
    matched = set()
    for r in rows(a.input):
        src = r.get('source')
        if src not in (PERSONA, ROBOTS):
            continue
        if src == PERSONA:
            stats['persona_seen'] += 1
            rid = r.get('id')
            if rid not in audit or rid in matched or audit[rid]['line'] != stats['persona_seen']:
                raise ValueError(f'Mismatched audit/source at Persona row {stats["persona_seen"]}: {rid}')
            matched.add(rid)
            status = audit[rid]['status']
            if rid in excluded or status not in UNKNOWN | {PASS}:
                stats['persona_excluded_'+status] += 1
                continue
            bucket = 'pass' if status == PASS else 'unknown'
        else:
            stats['robots_seen'] += 1
            bucket = 'robots'
        v = convert(r, src)
        if v is None:
            stats[bucket+'_structure_rejected'] += 1
            continue
        if screen is not None and screen.search(key(v)):
            stats[bucket+'_benchmark_overlap'] += 1
            continue
        pools[bucket].append(v)
    if matched != set(audit):
        raise ValueError('Incomplete Persona source vs audit')
    # Fixed priority: general instructions, PASS, then UNKNOWN. Randomized within each.
    rng = random.Random(a.seed)
    keys, ids = set(), set()
    unique = {}
    for bucket in ('robots', 'pass', 'unknown'):
        items = pools[bucket]
        rng.shuffle(items)
        unique[bucket] = []
        for r in items:
            k, rid = key(r), r['id']
            if k in keys or rid in ids:
                stats[bucket+'_dedup_rejected'] += 1
                continue
            keys.add(k); ids.add(rid); unique[bucket].append(r)
    robots, passed, unknown = (unique[k] for k in ('robots','pass','unknown'))
    # Maximal exact tested ratio: 10 general + 7 PASS + 3 UNKNOWN per block.
    blocks = min(len(robots)//10, len(passed)//7, len(unknown)//3)
    if blocks < 1:
        raise ValueError('Not enough eligible rows to form one exact 50:50/70:30 block')
    full = robots + passed + unknown
    strict = robots[:10*blocks] + passed[:7*blocks] + unknown[:3*blocks]
    rng.shuffle(full); rng.shuffle(strict)
    a.output_dir.mkdir(parents=True)
    output = {}
    for filename, records in [('instruction_strict_pool.jsonl', full), ('instruction_strict.jsonl', strict)]:
        path = a.output_dir / filename
        write_rows(path, records)
        output[filename] = {'rows': len(records), 'sha256': sha(path),
                            'counts': dict(Counter('robots' if r['subset']==ROBOTS else ('pass' if audit[r['id']]['status']==PASS else 'unknown') for r in records))}
    summary = {'source': 'allenai/tulu-3-sft-mixture', 'split': 'train', 'revision': a.revision,
               'seed': a.seed, 'audit_sha256': sha(a.audit), 'candidate_sha256': sha(a.candidates),
               'benchmark_screened': screen is not None, 'benchmark_sources_for_exclusion_only': benchmark_meta,
               'benchmark_unique_prompts': num_prompts, 'statistics': dict(stats),
               'maximal_exact_ratio_blocks': blocks, 'outputs': output,
               'limitations': ['Only No Robots and Persona IF are included, not the entire Tulu-3 mixture.',
                               'PASS reflects checked constraints only; UNKNOWN is unverified.',
                               'Full pool does not preserve experimental PASS fraction.',
                               'Benchmark screen checks normalized full prompt substrings in user prompts; paraphrases or other contamination may remain.',
                               'Audit join uses ID/source/position, not raw text hashes; original audited input must be unchanged.',
                               'No renderer token checks or final multi-task screening performed. Original dataset revision must be verified.']}
    write_json(a.output_dir/'curation.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Saved:', a.output_dir.resolve())
    print('No benchmark records exported. Trainer must screen the final mixture and check tokens.')

if __name__ == '__main__':
    main()
