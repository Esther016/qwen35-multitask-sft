"""One-line fix for the pinned inspect_evals IFEval loader (run once after installing requirements).

The current Hugging Face copy of google/IFEval stores some `kwargs` entries as JSON strings,
but inspect_evals' record_to_sample() calls .items() on them and crashes with
"'str' object has no attribute 'items'". This parses such strings first. Scoring code is unchanged.
"""
import importlib.util
f = importlib.util.find_spec("inspect_evals.ifeval.ifeval").origin
s = open(f).read()
old = 'kwargs = {k: v for k, v in record["kwargs"][index].items() if v}'
new = ('raw = record["kwargs"][index]\n'
       '        raw = __import__("json").loads(raw) if isinstance(raw, str) else raw\n'
       '        kwargs = {k: v for k, v in (raw or {}).items() if v}')
if old in s:
    open(f, "w").write(s.replace(old, new)); print("patched:", f)
elif "isinstance(raw, str)" in s:
    print("already patched:", f)
else:
    raise SystemExit(f"pattern not found in {f}; check the inspect_evals version")
