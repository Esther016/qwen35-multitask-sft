"""Conservative offline Persona IF audit v3. Python 3.11 + installed IFBench.
Run: python verify_if_pilot_v3.py
Optional independent pilot: python verify_if_pilot_v3.py --input another.jsonl --prefix holdout_v3
Self-test (no IFBench import): python verify_if_pilot_v3.py --self-test
No API, no deletion; only writes audit/report. Regex extraction is heuristic.
"""
import argparse
import json
import re
import random
from collections import Counter
from pathlib import Path

NUMS = dict(zip('zero one two three four five six seven eight nine ten'.split(), range(11)))
N = r'(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)'
REL = r'(?:exactly|no more than|at most|no longer than|at least)'
QUOTE = r'"[^"\n]+"|“[^”\n]+”|(?<!\w)\'[^\'\n]+\'(?!\w)|‘[^’\n]+’'
LOCAL = r'\b(?:each|every|per|(?:first|second|third|fourth|fifth|last|\d+(?:st|nd|rd|th))\s+(?:paragraph|section|item|sentence|letter|quote|word)|(?:paragraph|section|item|sentence)\s+\d+)\b'
AMBIG = r'\b(?:either|or|optional(?:ly)?|if possible|for example|such as|approximately|preferably|ideally|rather than)\b'
REG = None
UTIL = None

def number(s):
    return int(s) if s.isdecimal() else NUMS[s.lower()]

def relation(s):
    s = s.lower()
    return 'exact' if s == 'exactly' else 'min' if s == 'at least' else 'max'

def compare(v, n, op):
    return v == n if op == 'exact' else v >= n if op == 'min' else v <= n

def masked_quotes(s):
    return re.sub(QUOTE, lambda m: ' ' * len(m.group()), s)

def clauses(prompt):
    # Protect quoted text from being parsed as an instruction, and split sentence
    # boundaries outside quotes. Semicolon/newline are also boundaries.
    mask = masked_quotes(prompt)
    pos = 0
    boundaries = [(m.start(), m.end()) for m in re.finditer(r'[.!?;](?=\s|$)|\n', mask)]
    for m in re.finditer(r'[.!?]["”’](?=\s+(?:Make sure|Ensure|Additionally|Please|The response|The answer)\b)', prompt):
        boundaries.append((m.end(), m.end()))
    for start,end in sorted(set(boundaries)):
        if start < pos: continue
        yield prompt[pos:start].strip(), mask[pos:start].strip()
        pos = end
    yield prompt[pos:].strip(), mask[pos:].strip()

def extract(prompt):
    rules, skipped = [], []
    def add(typ, ev, **kw):
        rules.append(dict(type=typ, evidence=ev, scope=kw.pop('scope','whole_response'), **kw))
    def skip(typ, ev, why):
        skipped.append(dict(type=typ, evidence=ev, reason=why))
    # Inputs with explicit source text, examples or embedded instructions need a
    # parser that distinguishes user requirements from quoted/source material.
    if '```' in prompt or re.search(r'\b(?:ignore|disregard) (?:the |any |previous )?(?:instruction|requirement)', prompt, re.I):
        return [], [dict(type='prompt', evidence='', reason='embedded code/instructions unsupported')]
    for c, _ in clauses(prompt):
        if not c: continue
        # Preserve offsets for extracting the original quoted strings.
        mask = masked_quotes(c)
        low = mask.lower()
        local = bool(re.search(LOCAL, low))
        ambig = bool(re.search(AMBIG, low))
        # Paragraph-local length only for explicit each/every or ordinal paragraph.
        para_scope = None
        if re.search(r'\b(?:each|every) paragraph\b|\bwords per paragraph\b|\bparagraphs?\s*,?\s*each\b', low):
            para_scope = 'each_paragraph'
        else:
            m = re.search(r'\b(first|second|third|fourth|fifth) paragraph\b', low)
            if m: para_scope = 'paragraph_' + str(['first','second','third','fourth','fifth'].index(m[1])+1)
        # Explicit per-unit scope, only if a requested number is present in
        # the prompt. Segmentation below requires numbered, recognizable units.
        unit_scope = None
        unit_m = re.search(r'\b(?:each|every) (strategy|summary|quote|letter|section|item)\b|\b(?:words|word) per (strategy|summary|quote|letter|section|item)\b',low)
        direct_unit = re.search(rf'\b({N})\s+(quotes|letters|strategies|summaries|sections|items)\b[^.!?;]{{0,100}},\s*each\s+{REL}',low)
        if direct_unit:
            u={'strategies':'strategy','summaries':'summary'}.get(direct_unit[2],direct_unit[2][:-1])
            unit_scope=('each_'+u,number(direct_unit[1]))
        if unit_m:
            unit = unit_m[1] or unit_m[2]
            plural = {'strategy':'strategies','summary':'summaries'}.get(unit,unit+'s')
            expected = re.search(rf'\b({N})\s+(?:distinct\s+)?{plural}\b',masked_quotes(prompt),re.I)
            if expected: unit_scope=('each_'+unit,number(expected[1]))
        # Capitalized word counts precede ordinary length counts.
        caps = [
            rf'\b(?:number|count) of words in (?:all capital letters|uppercase)\s+(?:must be|should be|is|be)\s+({REL})\s+({N})\b',
            rf'\b({REL})\s+({N})\s+words\s+(?:(?:are|should be|must be|can be|written)\s+)?in\s+(?:all capital letters|uppercase)\b',
        ]
        cap_spans = []
        for pat in caps:
            for m in re.finditer(pat, mask, re.I):
                cap_spans.append(m.span())
                if ambig or (local and not unit_scope):
                    skip('uppercase_words', c, 'local or ambiguous capital-word scope')
                else: add('uppercase_words', c, n=number(m[2]), op=relation(m[1]), **(dict(scope=unit_scope[0],units=unit_scope[1]) if unit_scope else {}))
        for m in re.finditer(rf'\b({REL})\s+({N})\s+words\b', mask, re.I):
            if any(a <= m.start() < b for a,b in cap_spans): continue
            # Exclude counts of words with a particular property or referring to
            # quoted words, not the length of the response.
            if re.match(r'\s+(?:(?:are|should be|must be|can be|written)\s+)?(?:in all capital letters|in uppercase|starting|beginning|ending|containing|with|from|that|which|using)\b', low[m.end():]):
                skip('word_count', c, 'restricted word class, not plain length'); continue
            if ambig or (local and not (para_scope or unit_scope)):
                skip('word_count', c, 'ambiguous or unsupported local scope'); continue
            scoped = para_scope or (unit_scope[0] if unit_scope else 'whole_response')
            # A local constraint may refer to a previous clause: require an
            # explicit whole-response or writing/length cue for global checks.
            if scoped == 'whole_response' and (re.search(r'\b(?:paragraph|section|summary|quote|letter|strategy|item|sentence|title|heading)s?\b', low) and not re.search(r'\b(?:entire|whole|total)\s+(?:response|answer|output|text)\b', low)):
                skip('word_count', c, 'part length may be intended'); continue
            if scoped == 'whole_response' and not re.search(r'\b(?:response|answer|output|article|text|essay|description|write|respond|reply|word count)\b',low):
                skip('word_count', c, 'no explicit global length cue'); continue
            add('word_count', c, n=number(m[2]), op=relation(m[1]), scope=scoped, **(dict(units=unit_scope[1]) if unit_scope and not para_scope else {}))
        # Plain paragraph count. Avoid inferring a paragraph count from an
        # ordinal mention or asking about paragraphs in source material.
        for m in re.finditer(rf'\b(?:in|into|contain(?:s)?|consist of|be)\s+(?:exactly\s+)?({N})\s+paragraphs?\b|\b({N})\s+paragraphs?\s+long\b', mask, re.I):
            if not ambig and not re.search(r'\b(?:at least|at most|no more than)\b',low):
                add('paragraph_count', c, n=number(m[1] or m[2]), op='exact')
        # Whole-response case only: grammatical subject must be the answer.
        if not cap_spans and not local and not ambig and re.search(r'\b(?:response|answer|output|instruction|description|article|text)\s+(?:(?:should|must)\s+be|is|in)\s+(?:written\s+in\s+|in\s+)?(?:english\s+and\s+)?(?:all capital letters|all uppercase)\b',low):
            add('uppercase_entire', c)
        # Explicit JSON formatting; distinguish raw JSON-only from a fenced
        # JSON payload, which the classic IFBench checker accepts.
        json_clause = re.split(r',\s*(?:making sure|ensuring|with each|and each)\b',low,maxsplit=1)[0]
        if not re.search(LOCAL,json_clause) and not re.search(AMBIG,json_clause) and re.search(r'\b(?:return|output|respond|reply)\s+(?:only\s+|in\s+|with\s+|a\s+|valid\s+)*json\b|\b(?:in|as)\s+(?:a\s+|valid\s+)?json\s+format\b|\bformatted as (?:valid )?json\b',json_clause):
            if not re.search(r'\b(?:not|without|avoid|no)\s+(?:use\s+)?json\b',low):
                add('json', c, raw_only=bool(re.search(r'\b(?:only json|raw json|no (?:markdown|code fences))\b',low)))
        if not local and not ambig and re.search(r'\b(?:no commas|without commas|do not use commas|don.t use commas)\b', low):
            add('no_comma', c)
        # Quoted, explicit word/keyword constraints, not unquoted references.
        # We use literal whole-word matching for simple terms, not arbitrary regex.
        lm = re.search(r'\b(?:(do not include|do not use|exclude|avoid|must not contain|must not include|should not include)|(includes?|contains?|use))\s+(?:the\s+)?(?:following\s+)?(keywords?|words?)\s*:?\s*', mask, re.I)
        if lm and not local and not ambig:
            # Whitespace masking may eat the first quoted payload: use end of
            # keyword group rather than the match's trailing whitespace.
            tail = c[lm.end(3):]
            q = list(re.finditer(QUOTE,tail))
            if q and not tail[:q[0].start()].strip(' :'):
                gaps = [tail[a.end():b.start()] for a,b in zip(q,q[1:])]
                rest = tail[q[-1].end():].strip()
                # Only an unambiguous quoted list; don't absorb another clause.
                if all(re.fullmatch(r'\s*(?:,\s*)?(?:and\s*)?',g,re.I) for g in gaps) and (not rest or re.fullmatch(r',?\s*(?:in (?:your|the) (?:response|answer|output|text|chant|description))',rest,re.I)):
                    terms = [x.group()[1:-1].rstrip(',.') if len(q)>1 else x.group()[1:-1] for x in q]
                    if all(re.fullmatch(r'[A-Za-z0-9]+(?:[- ][A-Za-z0-9]+)*', t) for t in terms):
                        add('forbidden_keywords' if lm[1] else 'required_keywords', c, terms=terms)
        # Exact literal start/end: only fully quoted text with explicit boundary.
        bm = re.search(r'\b(?:start|begin|end)\s+(?:the|your)\s+(?:response|answer|output|text)\s+with\s*:?\s*|\b(?:response|answer|output|text)\s+(?:must|should)\s+(?:start|begin|end)\s+with\s*:?\s*',mask,re.I)
        if bm and not local and not ambig:
            q = list(re.finditer(QUOTE,c[bm.start():]))
            if len(q)==1 and not c[bm.start()+q[0].end():].strip():
                add('ends_with' if re.search(r'\bend\b',bm[0],re.I) else 'starts_with',c,text=q[0].group()[1:-1])
        # Flat Markdown bullet list only: explicit exact total count.
        m = re.search(rf'\b(?:exactly\s+({N})\s+bullet points|(?:a |one )?bullet(?:ed)? list (?:of|with)\s+({N})\s+(?:items|points|entries))\b',mask,re.I)
        if m and not local and not ambig:
            add('bullet_count',c,n=number(m[1] or m[2]),op='exact')
    unique = {}
    for rule in rules:
        key = json.dumps({k:v for k,v in rule.items() if k!='evidence'},sort_keys=True)
        unique.setdefault(key,rule)
    return list(unique.values()), skipped

def bench(key,text,**kwargs):
    global REG,UTIL
    if REG is None:
        from ifbench import instructions_registry, instructions_util
        REG,UTIL=instructions_registry.INSTRUCTION_DICT,instructions_util
    checker=REG[key](key)
    checker.build_description(**kwargs)
    return bool(checker.check_following(text))

def paragraphs(text):
    # Plain prose only; titles/list/table/fences do not have uniquely defined
    # paragraph boundaries. Single line breaks are not paragraph separators.
    if re.search(r'(?m)^\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s|\*\*|---+$|```|\|)|\b(?:Title|Section \d+)\s*:',text): return None
    blocks=[b.strip() for b in re.split(r'\n\s*\n',text.strip()) if b.strip()]
    if any(not re.search(r'[.!?]["”\']?$', b) for b in blocks): return None
    return blocks

def named_parts(text, scope, count):
    if not 1 <= count <= 100: return None
    unit=scope.removeprefix('each_')
    if unit=='section' and re.search(r'(?im)^\s*(?:\*\*)?(?:postscript|p\.?s\.?)\s*[:.]',text): return None
    if unit=='quote':
        # Standalone quotes only, no attempt to extract arbitrary quotations
        # inside prose. Allow numbered quote labels and separator-only lines.
        lines=[l.strip() for l in text.splitlines() if l.strip()]
        parts=[]
        for l in lines:
            if re.fullmatch(r'(?:\*+|[-_]{3,}|(?:\*\*)?Quote\s+\d+:?(?:\*\*)?)',l,re.I): continue
            if not re.fullmatch(QUOTE,l): return None
            parts.append(l[1:-1])
        return parts if len(parts)==count else None
    label={'summary':r'(?:Summary|Study)','item':'Item'}.get(unit,unit)
    # Require consecutive, numbered headings at the beginning of lines; no
    # guessing from blank lines alone. Remove heading line from word counts.
    pat=rf'^\s*(?:[-*+]\s+)?(?:#{{1,6}}\s+)?(?:\*\*)?{label}\s+(\d+)\b[^\n]*$'
    matches=list(re.finditer(pat,text,re.I|re.M))
    if [int(m[1]) for m in matches]!=list(range(1,count+1)): return None
    if text[:matches[0].start()].strip(): return None
    parts=[re.sub(r'(?m)^\s*(?:[-*+]\s+|\d+\.\s+|[-*_]{3,}\s*$)','',text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)]).strip() for i,m in enumerate(matches)]
    if not all(parts): return None
    return parts

def check(rule, text):
    typ,scope = rule['type'],rule['scope']
    n,op=rule.get('n'),rule.get('op')
    def out(p, observed=None, reason=None, backend='python'):
        return dict(passed=p, observed=observed, reason=reason, backend=backend)
    if typ=='word_count':
        parts=[text]
        if scope!='whole_response':
            parts=named_parts(text,scope,rule['units']) if 'units' in rule else paragraphs(text)
            if parts is None: return out(None,reason='ambiguous part/paragraph segmentation')
            if scope.startswith('paragraph_'):
                i=int(scope.split('_')[1])-1
                if i>=len(parts): return out(None,reason='requested paragraph not confidently located')
                parts=[parts[i]]
        # Avoid assigning a word count to JSON/code: lexical units are unclear.
        if any('```' in p or re.match(r'\s*[\[{]',p) for p in parts): return out(None,reason='word count of code/JSON ambiguous')
        observations=[]; verdicts=[]
        for p in parts:
            if op=='exact':
                b=bench('length_constraints:number_words',p,num_words=n,relation='at least') and bench('length_constraints:number_words',p,num_words=n+1,relation='less than')
            else:
                b=bench('length_constraints:number_words',p,num_words=n+(op=='max'),relation='less than' if op=='max' else 'at least')
            v=UTIL.count_words(p); w=len(p.split())
            observations.append(dict(ifbench=v,whitespace=w))
            vv=b if b==compare(w,n,op) else None
            if 'units' in rule and scope!='each_quote' and op!='max' and vv is False and min(v,w)<n:
                vv=None  # unit headers might contribute to count
            verdicts.append(vv)
        # A definite violation in a confidently located part can flag the row.
        final=False if False in verdicts else None if None in verdicts else True
        return out(final,observations,'count or heading convention uncertain' if None in verdicts else ('numbered unit bodies, headings excluded' if 'units' in rule else None),'ifbench + whitespace cross-check')
    if typ=='paragraph_count':
        p=paragraphs(text)
        return out(None,reason='ambiguous paragraph segmentation') if p is None else out(len(p)==n,len(p))
    if typ=='uppercase_words':
        if 'units' in rule:
            parts=named_parts(text,scope,rule['units'])
            if parts is None: return out(None,reason='ambiguous named-unit segmentation')
            checks=[check({k:v for k,v in {**rule,'scope':'whole_response'}.items() if k!='units'},p) for p in parts]
            verdicts=[c['passed'] for c in checks]
            return out(False if False in verdicts else None if None in verdicts else True,[c['observed'] for c in checks],reason='numbered unit bodies, headings excluded')
        if re.search(r'(?<!\w)#[A-Z]+\b',text): return out(None,reason='uppercase hashtag ambiguity')
        words=re.findall(r'\b[A-Z]{2,}\b',text)
        # Single-letter tokens or mixed alphanumerics can change uppercase-word counts.
        alternative=re.findall(r'\b[A-Z]+\b',text)
        if compare(len(words),n,op)!=compare(len(alternative),n,op): return out(None,{'words':words,'with_single_letters':alternative},'single-letter token ambiguity')
        return out(compare(len(words),n,op),{'count':len(words),'words':words})
    if typ=='uppercase_entire':
        t=re.sub(r'^\s*```[^\n]*\n|\n\s*```\s*$','',text)
        return out(t.isupper())
    if typ=='json':
        b=bench('detectable_format:json_format',text)
        if rule.get('raw_only'):
            try: json.loads(text); raw=True
            except ValueError: raw=False
            return out(b and raw,{'raw_json':raw},backend='ifbench + json.loads')
        return out(b,backend='ifbench')
    if typ=='no_comma': return out(bench('punctuation:no_comma',text),text.count(','),backend='ifbench')
    if typ in ('required_keywords','forbidden_keywords'):
        obs={t:len(re.findall(r'(?<!\w)'+re.escape(t)+r'(?!\w)',text,re.I)) for t in rule['terms']}
        if typ=='required_keywords':
            b=bench('keywords:existence',text,keywords=[r'(?<!\w)'+re.escape(t)+r'(?!\w)' for t in rule['terms']])
            return out(b,obs,backend='ifbench (escaped whole-word patterns)')
        b=bench('keywords:forbidden_words',text,forbidden_words=[re.escape(t) for t in rule['terms']])
        expected=not any(obs.values())
        return out(b if b==expected else None,obs,'boundary convention disagreement' if b!=expected else None,'ifbench + literal cross-check')
    if typ in ('starts_with','ends_with'):
        t=text.strip(); target=rule['text']
        p=t.startswith(target) if typ=='starts_with' else t.endswith(target)
        # Markdown wrappers can make the visible start/end ambiguous.
        if not p and re.search(r'(^\s*[*#`]|[*`-]\s*$)',t): return out(None,reason='Markdown boundary ambiguity')
        return out(p,{'expected':target})
    if typ=='bullet_count':
        lines=text.splitlines(); bullets=[l for l in lines if re.match(r'^\s*[-*+]\s+\S',l)]
        if not bullets or any(re.match(r'^\s+[-*+]\s+',l) for l in bullets): return out(None,reason='not a clear flat Markdown bullet list')
        return out(len(bullets)==n,len(bullets))
    raise ValueError(typ)

def self_test():
    def types(p): return {(r['type'],r['scope']) for r in extract(p)[0]}
    assert ('uppercase_words','whole_response') in types('The number of words in all capital letters is exactly 2.')
    assert ('word_count','whole_response') not in types('The number of words in all capital letters is exactly 2.')
    assert ('word_count','whole_response') not in types('Each strategy should be detailed in no more than 100 words.')
    assert ('word_count','each_strategy') in types('Provide two distinct strategies. Each strategy should be detailed in no more than 100 words.')
    assert named_parts('**Strategy 1: A**\n\n- First action.\n\n**Strategy 2: B**\n\n- Second action.','each_strategy',2)==['First action.','Second action.']
    assert ('word_count','each_quote') in types('Provide two quotes about composting, each no longer than 15 words.')
    assert named_parts('Quote 1\n******\n"First words."\nQuote 2\n******\n"Second words."','each_quote',2)==['First words.','Second words.']
    assert ('word_count','each_paragraph') in types('Write this in 3 paragraphs, each containing exactly 100 words.')
    assert ('word_count','paragraph_3') in types('The third paragraph should be exactly 100 words long.')
    assert ('word_count','whole_response') in types('Please provide your response in exactly 15 words.')
    # Explicit supported list and disjunction rejection.
    assert ('required_keywords','whole_response') in types('Include the keywords "roar", "victory", and "spirit".')
    assert ('forbidden_keywords','whole_response') in types('Exclude the words "magic" and "warrior".')
    assert ('required_keywords','whole_response') not in types('Include the words "red" or "blue".')
    assert ('json','whole_response') in types('Ensure the entire output is formatted as valid JSON.')
    assert ('ends_with','whole_response') in types('End your response with "Thank you!".')
    r=extract('The number of words in all capital letters is exactly 4.')[0][0]
    assert check(r,'MIGHT PRIDE OURS FIGHT FIGHT FIGHT!')['passed'] is False
    assert check(r,'AMAZING INCREDIBLE #BGT')['passed'] is None
    assert paragraphs('One sentence.\n\nAnother sentence!')==['One sentence.','Another sentence!']
    assert paragraphs('**Heading**\n\nSome text.') is None
    print('Self-test passed (extraction and pure Python checks only; IFBench not imported).')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='persona_if_pilot.jsonl'); ap.add_argument('--prefix',default='persona_if_v3'); ap.add_argument('--self-test',action='store_true'); args=ap.parse_args()
    if args.self_test: self_test(); return
    src=Path(args.input); audit=Path(args.prefix+'_audit.jsonl'); report=Path(args.prefix+'_review.txt')
    if any(src.resolve()==x.resolve() for x in (audit,report)): raise ValueError('Output must not overwrite input')
    totals=Counter(); stats=Counter(); rows=[]
    with src.open(encoding='utf-8') as f,audit.open('w',encoding='utf-8') as dst:
        for lineno,line in enumerate(f,1):
            if not line.strip(): continue
            row=json.loads(line); msgs=row.get('messages',[])
            result={'line':lineno,'id':row.get('id'),'source':row.get('source'),'checks':[],'skipped_rules':[]}
            if len(msgs)!=2 or [m.get('role') for m in msgs]!=['user','assistant'] or not all(isinstance(m.get('content'),str) for m in msgs):
                status='unknown_multiturn'
            else:
                rules,skipped=extract(msgs[0]['content']); result['skipped_rules']=skipped
                for r in rules:
                    try: verdict=check(r,msgs[1]['content'])
                    except Exception as e: verdict={'passed':None,'reason':f'{type(e).__name__}: {e}','backend':'checker_error'}
                    result['checks'].append({**r,**verdict}); v=verdict['passed']; stats[(r['type'],'ERROR' if verdict['backend']=='checker_error' else 'UNKNOWN' if v is None else 'PASS' if v else 'FAIL')]+=1
                v=[x['passed'] for x in result['checks']]
                status='flagged' if False in v else ('review_needed' if None in v else 'passed_checked_constraints') if v else 'unknown_scoped_rule' if skipped else 'unknown_no_rule'
            result['status']=status; totals[status]+=1; rows.append((result,msgs)); dst.write(json.dumps(result,ensure_ascii=False)+'\n')
    total=len(rows); decided=sum(any(c['passed'] is not None for c in a['checks']) for a,_ in rows); mapped=sum(bool(a['checks']) for a,_ in rows)
    print('Audit v3:',dict(totals)); print(f'Mapped coverage: {mapped}/{total}; determinate coverage: {decided}/{total}')
    for (rule,status),num in sorted(stats.items()): print(f'  {rule:22} {status:8} {num}')
    # Include random PASS and UNKNOWN examples to inspect both precision and
    # missed constraints, not only failures. Reports have full original texts.
    rng=random.Random(42)
    with report.open('w',encoding='utf-8') as f:
        f.write('V3 audit: candidate violations, not automatic deletion. PASS only covers checked constraints.\n')
        for status in ('flagged','review_needed','unknown_scoped_rule','passed_checked_constraints','unknown_no_rule'):
            group=[(a,m) for a,m in rows if a['status']==status]; count=len(group)
            if status not in ('flagged','review_needed'): group=rng.sample(group,min(10,count))
            f.write(f'\n### {status}: showing {len(group)} of {count} ###\n')
            for a,m in group:
                f.write('\n'+'='*70+'\n'+json.dumps(a,ensure_ascii=False)+'\n')
                for msg in m: f.write('\n'+str(msg.get('role','')).upper()+':\n'+str(msg.get('content',''))+'\n')
    print('Saved:',audit.resolve(),report.resolve(),sep='\n'); print('Training data unchanged. No API calls.')

if __name__=='__main__': main()
