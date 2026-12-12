import sys, os, json, types, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ['SFT_FAKE_RENDERER'] = '1'
fake = types.ModuleType('tinker'); fake.AdamParams = lambda **k: k; sys.modules['tinker'] = fake
import sft_ab
sft_ab.mean_nll = lambda out, ds: 1.0
from pathlib import Path
class F:
    def __init__(s, v): s.v = v
    def result(s): return s.v
class Client:
    def __init__(s, crash_at=None, log=None): s.crash_at, s.log, s.n = crash_at, log, 0
    def forward_backward(s, ds, loss_fn):
        s.n += 1
        if s.crash_at and s.n == s.crash_at: raise KeyboardInterrupt('simulated crash')
        return F(types.SimpleNamespace(loss_fn_outputs=[]))
    def optim_step(s, p): s.log.append(1); return F(None)
    def save_state(s, name): return F(types.SimpleNamespace(path='state://' + name))
    def save_weights_for_sampler(s, name, ttl_seconds): return F(types.SimpleNamespace(path='sampler://' + name))

def setup(work):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    meta = {'tasks': {}}
    for t in sft_ab.TASKS:
        rows = [{'task': t, 'id': f'{t}{i}', 'line': i, 'messages': [{'role': 'user', 'content': 'q'*40}, {'role': 'assistant', 'content': 'a'*40}], 'tokens': 30, 'assistant_tokens': 11} for i in range(200)]
        p = work / f'pool_{t}.jsonl'; sft_ab.write_rows(p, rows); meta['tasks'][t] = {'sha256': sft_ab.sha(p)}
    sft_ab.dump(work / 'prepared.json', meta)

def cfg(name, epochs=1):
    c = dict(name=name, seed=1, instruction_n=100, math_n=0, math_repeat=1, code_n=100, batch_size=10, lr=2e-4, schedule='linear', rank=8, model=sft_ab.MODEL, renderer=sft_ab.RENDERER)
    if epochs != 1: c['epochs'] = epochs
    return c

def run(work, c, crash_at, save_every):
    steps = []
    def factory(state):
        steps.append(state['completed_steps']); return Client(crash_at, opt)
    opt = []
    try: st = sft_ab.train(work, c, 99, save_every, client_factory=factory)
    except KeyboardInterrupt: st = None
    return steps[0], len(opt), st

import tempfile; w = tempfile.mkdtemp() + '/w'; os.system(f'rm -rf {w}'); setup(w)
# 40 steps total (400 rows / bs 10). Case 1: crash at step 25 before first save (save_every=100)
s0, n, _ = run(w, cfg('a'), 26, 100); print('case1 run1 start', s0, 'opt steps', n)
s0, n, st = run(w, cfg('a'), None, 100); print('case1 run2 start', s0, 'opt steps', n, st['status']); assert s0 == 0 and n == 40
# Case 2: crash at step 25 with save every 10 -> resume from 20
s0, n, _ = run(w, cfg('b'), 26, 10); s0, n, st = run(w, cfg('b'), None, 10); print('case2 resume start', s0, 'opt', n); assert s0 == 20 and n == 20
# Case 3: epochs=2 token shares
rows, summ, tot = sft_ab.build_mixture(sft_ab.load_pools(w), cfg('c', 2))
print('epochs2 shares', {k: v['token_share'] for k, v in summ.items()}, 'tot', tot, 'rows', len(rows))
assert abs(sum(v['token_share'] for v in summ.values()) - 1) < 1e-3 and tot == 2 * sum(v['tokens'] for v in summ.values())
# Case 4: crash after final state saved -> no retraining
st = json.load(open(f'{w}/runs/b/run.json')); print('final_state_path' in st, st['status'])
r = json.load(open(f'{w}/runs/a/run.json')); r.update(status='running'); r.pop('checkpoint_path'); sft_ab.dump(f'{w}/runs/a/run.json', r)
s0, n, st = run(w, cfg('a'), None, 100); print('case4 start', s0, 'opt', n, st['status']); assert s0 == 40 and n == 0
print('ALL OK')
