"""Build a mixed instruction candidate pool for the existing CPS375 trainer.
Standard library only. Does not train, use APIs, or modify original files.
The output is a candidate pool; the team's trainer must still screen and tokenize it.
"""
import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

PERSONA = 'ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980'
ROBOTS = {'no_robots', 'no_robots_converted'}


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f'{path}:{i}: expected JSON object')
                yield value


def clean(text):
    return unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip()


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def single_turn(row, subset):
    if row.get('split', 'train') != 'train':
        return None
    ms = row.get('messages')
    if not isinstance(ms, list) or not all(isinstance(m, dict) for m in ms):
        return None
    if [m.get('role') for m in ms] not in (['user','assistant'], ['system','user','assistant']):
        return None
    if not all(isinstance(m.get('content'), str) and m['content'].strip() for m in ms):
        return None
    out = {'id': row.get('id'), 'subset': subset, 'split': 'train',
           'messages': [{'role': m['role'], 'content': clean(m['content'])} for m in ms]}
    if row.get('source_file') is not None:
        out['source_file'] = row['source_file']
    return out


def key(row):
    return normalize(next(m['content'] for m in row['messages'] if m['role']=='user'))


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def collect_unique(candidates, n, rng, used, used_ids):
    rng.shuffle(candidates)
    result=[]
    for row in candidates:
        k=key(row)
        id_=row['id']
        if k in used or (id_ is not None and id_ in used_ids):
            continue
        result.append(row)
        used.add(k)
        if id_ is not None:
            used_ids.add(id_)
        if len(result)==n:
            break
    if len(result)!=n:
        raise ValueError(f'Only {len(result)} unique eligible candidates for quota {n}.')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('instruction_clean.jsonl'))
    p.add_argument('--candidates', type=Path, default=Path('persona_if_full_candidates.jsonl'))
    p.add_argument('--reference-instruction', type=Path, help='Optional original No Robots instruction.jsonl from teammate; preferred for continuity.')
    p.add_argument('--no-robots', type=int, default=800)
    p.add_argument('--persona', type=int, default=800)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--include-candidates', action='store_true', help='Disable provisional 74-row exclusion.')
    p.add_argument('--output-dir', type=Path, default=Path('instruction_v2_delivery'))
    a=p.parse_args()
    if min(a.no_robots,a.persona)<=0:
        p.error('Both quotas must be positive.')
    if a.output_dir.exists():
        raise FileExistsError(f'{a.output_dir} exists; choose a new output directory.')
    flags={} 
    if not a.include_candidates:
        for r in rows(a.candidates):
            if r.get('source') != PERSONA or r.get('status') != 'flagged' or not isinstance(r.get('id'),str) or not r['id']:
                raise ValueError('Unexpected conservative candidate record; refusing exclusion.')
            if r['id'] in flags:
                raise ValueError('Duplicate candidate ID.')
            flags[r['id']]=r
    robots=[]; persona=[]; stats=Counter(); found=set()
    for row in rows(a.input):
        src=row.get('source')
        if not isinstance(src,str):
            continue
        if src==PERSONA:
            stats['persona_seen']+=1
            if row.get('id') in flags:
                found.add(row['id']);stats['persona_provisional_excluded']+=1;continue
            v=single_turn(row,src)
            if v is None: stats['persona_structure_rejected']+=1
            else: persona.append(v)
        elif not a.reference_instruction and src.rsplit('/',1)[-1].casefold() in ROBOTS:
            stats['no_robots_seen']+=1
            v=single_turn(row,src)
            if v is None: stats['no_robots_structure_rejected']+=1
            else: robots.append(v)
    if set(flags)!=found:
        raise ValueError(f'{len(set(flags)-found)} candidate IDs not found in original Persona IF source.')
    if a.reference_instruction:
        for row in rows(a.reference_instruction):
            src=row.get('subset',row.get('source'))
            if not isinstance(src,str) or src.rsplit('/',1)[-1].casefold() not in ROBOTS:
                raise ValueError('Reference instruction file must contain No Robots subset metadata.')
            stats['no_robots_seen']+=1
            v=single_turn(row,src)
            if v is None: stats['no_robots_structure_rejected']+=1
            else: robots.append(v)
    used=set(); ids=set()
    rng=random.Random(a.seed)
    selected=collect_unique(robots,a.no_robots,rng,used,ids)+collect_unique(persona,a.persona,rng,used,ids)
    rng.shuffle(selected)
    a.output_dir.mkdir()
    out=a.output_dir/'instruction.jsonl'
    with out.open('x',encoding='utf-8',newline='\n') as f:
        for row in selected: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    # Deliberately not named manifest.json: the team's trainer requires all three tasks.
    entry={'task':'instruction','file':'instruction.jsonl','source':'allenai/tulu-3-sft-mixture','split':'train'}
    report={'manifest_entry':entry,'seed':a.seed,'requested_pool':{'no_robots':a.no_robots,'persona_if':a.persona},
            'selected_by_subset':dict(Counter(r['subset'] for r in selected)), 'pool_size':len(selected),
            'input_statistics':dict(stats),'provisional_exclusion_enabled':not a.include_candidates,
            'excluded_candidate_ids':len(found),'reference_instruction':str(a.reference_instruction) if a.reference_instruction else None,
            'sha256':sha(out),'candidate_file_sha256':sha(a.candidates) if not a.include_candidates else None,
            'normalization':'NFC, LF, outer whitespace trimmed; single turn plus optional system; normalized user prompt dedup within exported pool',
            'limitations':['Not a final training selection; trainer shuffles and screens again.', 'No benchmark screen or renderer token count performed here.', 'Source revision must be supplied from actual download provenance; do not invent it.', 'Provisional exclusions are not confirmed bad labels.']}
    (a.output_dir/'instruction_curation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('Saved:',out.resolve())
    print('Next: merge manifest_entry into the existing three-task manifest, verify source revision, run preflight. Original data unchanged.')

if __name__=='__main__':
    main()
