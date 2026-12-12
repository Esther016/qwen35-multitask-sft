"""Prepare all Persona IF rows; after V3 audit, sample a conservative candidate pool.
No rows are deleted. Standard library only. Run in the dataset directory.
"""
import argparse, json, random, re
from collections import Counter
from pathlib import Path

SOURCE = "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980"
MAIN = Path("instruction_clean.jsonl")
FULL = Path("persona_if_full.jsonl")
AUDIT = Path("persona_if_full_v3_audit.jsonl")
CANDIDATES = Path("persona_if_full_candidates.jsonl")
REPORT = Path("persona_if_full_candidate_review.txt")

def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def prepare():
    if FULL.exists():
        raise FileExistsError(f"{FULL} already exists; no file was overwritten.")
    count = 0
    with FULL.open("x", encoding="utf-8") as out:
        for row in rows(MAIN):
            if row.get("source") == SOURCE:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    print(f"Persona IF rows: {count}")
    print(f"Saved: {FULL.resolve()}")
    print("Original data unchanged.")

def candidate(row, audit):
    """New conservative selection policy; does not claim correctness.
    Select only unambiguous plain-text exact length candidates.
    """
    if audit.get("status") != "flagged":
        return False
    msgs = row.get("messages", [])
    if len(msgs) != 2 or [m.get("role") for m in msgs] != ["user", "assistant"]:
        return False
    p, a = [m["content"] for m in msgs]
    if re.search(r"\b(?:verifiable instruction|repeat (?:the|this|your|initial) (?:request|prompt|instruction)|verbatim|generate (?:an? )?(?:instruction|prompt)|create (?:an? )?(?:instruction|prompt))\b",p,re.I):
        return False
    # Exclude code, lists, titles/signatures, markup and structured formats.
    if re.search(r"(?im)^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|(?:title|subject|dear|section|chapter|quote|p\.s\.)\b|[-*_]{3,}\s*$|\[\[|<<)|```|\*\*|__",
                 a):
        return False
    if re.search(r"\b(?:JSON|markdown|bullet points?|numbered list|code block|title|email|letter|headings?|postscript)\b",p,re.I):
        return False
    checks=audit.get("checks",[])
    wc=[c for c in checks if c.get("type")=="word_count"]
    if len(wc)!=1:
        return False
    c=wc[0]
    if c.get("passed") is not False or c.get("op")!="exact" or c.get("reason"):
        return False
    if c.get("backend")!="ifbench + whitespace cross-check":
        return False
    e=c.get("evidence","")
    if len(re.findall(r"\b\d+\s+words?\b", e, re.I)) != 1:
        return False
    if not re.search(r"\bexactly\s+\d+\s+words?\b", e,re.I):
        return False
    scope=c.get("scope")
    if scope=="whole_response":
        if not re.search(r"\b(?:response|answer|article|essay|story|speech|summary|text)\b",e,re.I):
            return False
        if re.search(r"\b(?:each|per|paragraph|section|sentence|item|quote|part|first|second|third|fourth)\b",e,re.I):
            return False
    elif scope=="each_paragraph":
        if not re.search(r"\beach\s+(?:paragraph\b|containing\b)",e,re.I):
            return False
    else:
        return False
    obs=c.get("observed")
    n=c.get("n")
    if not isinstance(obs,list) or not isinstance(n,int) or not obs:
        return False
    # Both count methods must put at least one part on the same side of n.
    return any(isinstance(x,dict) and isinstance(x.get("ifbench"),int) and isinstance(x.get("whitespace"),int)
               and (x["ifbench"]-n)*(x["whitespace"]-n)>0
               for x in obs)

def review():
    excluded={r["id"] for file in (Path("persona_if_pilot.jsonl"),Path("persona_if_holdout.jsonl"))
              for r in rows(file) if r.get("id") is not None}
    counts=Counter()
    pool=[]
    other=[]
    # Match by line and ID. Refuse incomplete/mismatched audits.
    from itertools import zip_longest
    for i,pair in enumerate(zip_longest(rows(FULL), rows(AUDIT)),1):
        row,audit=pair
        if row is None or audit is None:
            raise ValueError("Audit and input have different lengths.")
        if audit.get("line") != i or row.get("id") != audit.get("id") or row.get("source") != audit.get("source"):
            raise ValueError(f"Input/audit mismatch at row {i}.")
        counts[audit["status"]]+=1
        if candidate(row,audit):
            pool.append((row,audit))
        elif audit["status"]=="flagged":
            other.append((row,audit))
    for p in (CANDIDATES,REPORT):
        if p.exists():
            raise FileExistsError(f"{p} already exists; keep or rename it before rerunning.")
    with CANDIDATES.open("x",encoding="utf-8") as f:
        for row,a in pool:
            f.write(json.dumps(a,ensure_ascii=False)+"\n")
    rng=random.Random(20261120)
    unseen=[(r,a) for r,a in pool if r.get("id") not in excluded]
    sample=rng.sample(unseen,min(40,len(unseen)))
    other_unseen=[(r,a) for r,a in other if r.get("id") not in excluded]
    other_sample=rng.sample(other_unseen,min(10,len(other_unseen)))
    with REPORT.open("x",encoding="utf-8") as f:
        f.write("Candidate policy is provisional. No deletion. Samples exclude development and holdout IDs.\n")
        f.write(f"Total={sum(counts.values())}; statuses={dict(counts)}\n")
        f.write(f"Conservative candidate pool={len(pool)}; unseen={len(unseen)}; other flags={len(other)}\n")
        for title, group in [("CONSERVATIVE CANDIDATES",sample),("OTHER FLAGS (NOT SELECTED)",other_sample)]:
            f.write(f"\n### {title}: {len(group)} ###\n")
            for row, a in group:
                f.write("\n"+"="*70+"\n"+json.dumps(a,ensure_ascii=False)+"\n")
                for m in row["messages"]:
                    f.write("\n"+m["role"].upper()+":\n"+m["content"]+"\n")
    print("Statuses:",dict(counts))
    print("Conservative candidate pool:",len(pool))
    print("Other flagged (not candidates):",len(other))
    print("Fresh candidates sampled:",len(sample))
    print("Saved:",CANDIDATES.resolve(),REPORT.resolve(),sep="\n")
    print("No training data removed. No API calls.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["prepare","review"])
    args=ap.parse_args()
    if args.mode=="prepare":
        prepare()
    else:
        review()
