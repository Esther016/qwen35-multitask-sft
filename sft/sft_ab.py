"""CPS375 multi-task SFT: frozen cleaned ZIP -> preflight -> A/B LoRA runs on Tinker -> official eval.

Commands (run from anywhere; --repo points at the course repo clone):
  prepare  : verify ZIP checksums, convert schemas, benchmark-screen, render with role_colon, count tokens. No Tinker calls.
  plan     : print row/token counts and an estimated cost for a run config. No Tinker calls.
  train    : run one LoRA SFT config (requires --execute). Saves state every --save-every steps and resumes after a crash.
  eval     : run the course evaluation (evaluation.eval_all) on a run's final checkpoint.
  publish  : publish a run's final checkpoint (only do this for the checkpoint you submit).
  report   : table of all runs and their benchmark scores.

Nothing here trains on IFEval / MATH-500 / MBPP; those prompts are used only as an exclusion list.
"""
import argparse, hashlib, json, math, os, random, re, subprocess, sys, time, unicodedata, zipfile
from collections import Counter
from pathlib import Path

MODEL = "Qwen/Qwen3.5-9B-Base"
RENDERER = "role_colon"
TASKS = ("instruction", "math", "code")
PREFIX = "NLP_Final_Cleaned_Datasets/"
FILES = {"instruction": "data/instruction_final.jsonl", "math": "data/gsm8k_final.jsonl", "code": "data/code_final.jsonl"}
BENCHMARKS = [
    ("google/IFEval", "default", "966cd89545d6b6acfd7638bc708b98261ca58e84", "prompt"),
    ("HuggingFaceH4/MATH-500", "default", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "problem"),
    ("google-research-datasets/mbpp", "full", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "text"),
    ("google-research-datasets/mbpp", "sanitized", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "prompt"),
]
MAX_TOKENS = 4096
PRICE_PER_M = 1.463  # rough USD per 1M training tokens; an estimate only, not Tinker's billing


# ---------------------------------------------------------------- io helpers
def dump(p, x):
    p = Path(p); tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n", encoding="utf8"); tmp.replace(p)

def load(p):
    return json.loads(Path(p).read_text(encoding="utf8"))

def read_rows(p):
    with Path(p).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)

def write_rows(p, rows):
    p = Path(p); tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(p)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


# ---------------------------------------------------------------- rendering
_REN = None
def renderer():
    global _REN
    if _REN is None:
        if os.environ.get("SFT_FAKE_RENDERER"):  # offline self-test only
            _REN = "fake"
        else:
            from tinker_cookbook import renderers
            from tinker_cookbook.tokenizer_utils import get_tokenizer
            _REN = renderers.get_renderer(RENDERER, get_tokenizer(MODEL))
    return _REN

def to_datum(messages):
    """Return (datum, total_tokens, assistant_tokens). Loss on assistant tokens only."""
    ren = renderer()
    if ren == "fake":
        n = sum(len(m["content"]) for m in messages) // 4 + 8
        a = len(messages[-1]["content"]) // 4 + 1
        return {"n": n, "a": a}, n, a
    from tinker_cookbook import renderers
    from tinker_cookbook.supervised.data import conversation_to_datum
    d = conversation_to_datum(messages, ren, max_length=None,
                              train_on_what=renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES)
    w = d.loss_fn_inputs["weights"].tolist()
    return d, len(w), sum(1 for x in w if x > 0)


# ---------------------------------------------------------------- prepare
def to_messages(row, task):
    if task == "code":
        if row["metadata"]["provenance"]["split"] != "train":
            raise ValueError("non-train code row")
        ms = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["response"]}]
    else:
        if row.get("split", "train") != "train":
            raise ValueError("non-train row")
        ms = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    roles = [m["role"] for m in ms]
    if roles not in (["user", "assistant"], ["system", "user", "assistant"]):
        raise ValueError(f"unexpected roles {roles}")
    if not all(isinstance(m["content"], str) and m["content"].strip() for m in ms):
        raise ValueError("empty message")
    return ms

def benchmark_patterns():
    from datasets import load_dataset
    prompts, meta = set(), []
    for repo, config, rev, field in BENCHMARKS:
        d = load_dataset(repo, config, revision=rev)
        for split in d.values():
            for t in split[field]:
                if isinstance(t, str) and norm(t):
                    prompts.add(norm(t))
        meta.append({"repo": repo, "config": config, "revision": rev, "splits": {k: len(v) for k, v in d.items()}})
    return prompts, meta

def prepare(zip_path, work, code_pool, seed, skip_screen):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    if (work / "prepared.json").exists():
        raise FileExistsError(f"{work}/prepared.json exists; use a new --work folder to re-prepare")
    prompts, bmeta = (set(), []) if skip_screen else benchmark_patterns()
    print(f"benchmark exclusion prompts: {len(prompts)}", flush=True)
    seen, stats = set(), {}
    with zipfile.ZipFile(zip_path) as z:
        man = json.loads(z.read(PREFIX + "metadata/dataset_manifest.json"))
        mraw = z.read(PREFIX + "metadata/math_identity_map.jsonl")
        if hashlib.sha256(mraw).hexdigest() != man["payload_sha256"]["metadata/math_identity_map.jsonl"]:
            raise ValueError("math identity map checksum mismatch")
        math_ids = {r["final_line"]: r["stable_source_id"] for r in map(json.loads, mraw.splitlines())}
        for t in TASKS:
            entry = man["datasets"][t]; n = entry["records"]
            keep = set(random.Random(seed + 3).sample(range(1, n + 1), min(code_pool, n))) if t == "code" else None
            h = hashlib.sha256(); out = []; cnt = Counter(); count = 0
            with z.open(PREFIX + FILES[t]) as f:
                for i, line in enumerate(f, 1):
                    count = i; h.update(line)
                    if keep is not None and i not in keep:
                        continue
                    row = json.loads(line)
                    ms = to_messages(row, t)
                    key = tuple(norm(m["content"]) for m in ms if m["role"] == "user")
                    if prompts and any(p in k for k in key for p in prompts if len(p) <= len(k)):
                        cnt["benchmark_overlap"] += 1; continue
                    if key in seen:
                        cnt["cross_pool_duplicate"] += 1; continue
                    _, ntok, atok = to_datum(ms)
                    if ntok > MAX_TOKENS or atok == 0:
                        cnt["too_long_or_no_target"] += 1; continue
                    seen.add(key)
                    rid = math_ids[i] if t == "math" else row["id"]
                    out.append({"task": t, "id": rid, "line": i, "messages": ms, "tokens": ntok, "assistant_tokens": atok})
                    if len(out) % 5000 == 0:
                        print(f"  {t}: {len(out)} rows rendered", flush=True)
            if count != n or h.hexdigest() != entry["sha256"]:
                raise ValueError(f"{t}: frozen file mismatch (rows {count} vs {n} or sha256)")
            p = work / f"pool_{t}.jsonl"; write_rows(p, out)
            stats[t] = {"source_rows": n, "kept_rows": len(out), "excluded": dict(cnt),
                        "tokens": sum(r["tokens"] for r in out), "assistant_tokens": sum(r["assistant_tokens"] for r in out),
                        "sha256": sha(p)}
            print(t, json.dumps(stats[t]), flush=True)
    dump(work / "prepared.json", {"model": MODEL, "renderer": RENDERER, "seed": seed, "code_pool": code_pool,
                                  "benchmark_screen": not skip_screen, "benchmark_sources": bmeta, "tasks": stats,
                                  "zip": str(zip_path)})
    print("prepare done (no Tinker calls).", flush=True)


# ---------------------------------------------------------------- mixture
def load_pools(work):
    meta = load(Path(work) / "prepared.json")
    pools = {}
    for t in TASKS:
        p = Path(work) / f"pool_{t}.jsonl"
        if sha(p) != meta["tasks"][t]["sha256"]:
            raise ValueError(f"{p} changed since prepare")
        pools[t] = list(read_rows(p))
    return pools

def build_mixture(pools, cfg):
    """Instruction: first instruction_n rows (all by default). Math: first math_n rows (all by default) x math_repeat. Code: first code_n rows.
    Order within each pool is a fixed seed-shuffle, so different runs share the same examples."""
    sel = {}
    for t in TASKS:
        rows = list(pools[t]); random.Random(cfg["seed"] + TASKS.index(t)).shuffle(rows)
        sel[t] = rows
    inst = sel["instruction"][: cfg["instruction_n"]] if cfg["instruction_n"] else sel["instruction"]
    if cfg["code_n"] > len(sel["code"]):
        raise ValueError(f"code_n={cfg['code_n']} > code pool {len(sel['code'])}; prepare with a larger --code-pool")
    code = sel["code"][: cfg["code_n"]]
    mathr = (sel["math"][: cfg["math_n"]] if cfg["math_n"] else sel["math"]) * cfg["math_repeat"]
    base = inst + mathr + code
    rows = []
    for e in range(cfg.get("epochs", 1)):
        ep = list(base); random.Random(cfg["seed"] + 1000 * e).shuffle(ep); rows += ep
    summ = {}
    for t, rs in (("instruction", inst), ("math", mathr), ("code", code)):
        summ[t] = {"rows": len(rs), "unique_rows": len({r["id"] for r in rs}), "tokens": sum(r["tokens"] for r in rs)}
    per_epoch = sum(v["tokens"] for v in summ.values())
    for v in summ.values():
        v["token_share"] = round(v["tokens"] / per_epoch, 4)  # share within one pass; tokens are per epoch
    tot = per_epoch * cfg.get("epochs", 1)  # tokens actually trained on
    return rows, summ, tot

def batches_of(rows, bs):
    return [rows[i:i + bs] for i in range(0, len(rows), bs)]

def lr_at(step, total, base, schedule):
    if schedule == "constant":
        return base
    return base * (1 - 0.9 * step / max(1, total))  # linear decay to 10%

def run_cfg(args):
    return {"name": args.name, "seed": args.seed, "instruction_n": args.instruction_n, "math_n": args.math_n, "math_repeat": args.math_repeat,
            "code_n": args.code_n, "batch_size": args.batch_size, "lr": args.lr, "schedule": args.schedule,
            "rank": args.rank, "model": MODEL, "renderer": RENDERER,
            **({"epochs": args.epochs} if args.epochs != 1 else {})}

def plan(work, cfg):
    rows, summ, tot = build_mixture(load_pools(work), cfg)
    steps = math.ceil(len(rows) / cfg["batch_size"])
    est = tot * PRICE_PER_M / 1e6
    print(json.dumps({"config": cfg, "mixture": summ, "total_rows": len(rows), "total_tokens": tot,
                      "steps": steps, "estimated_train_usd": round(est, 2)}, indent=2))
    return rows, summ, tot, steps, est


# ---------------------------------------------------------------- train
def mean_nll(out, ds):
    vals = []
    for item, d in zip(out.loss_fn_outputs, ds):
        lp = item["logprobs"].tolist(); w = d.loss_fn_inputs["weights"].tolist()
        den = sum(w)
        if den > 0:
            vals.append(-sum(a * b for a, b in zip(lp, w)) / den)
    return sum(vals) / max(1, len(vals))

def train(work, cfg, max_spend, save_every, client_factory=None):
    work = Path(work); rdir = work / "runs" / cfg["name"]; rdir.mkdir(parents=True, exist_ok=True)
    state_p = rdir / "run.json"
    rows, summ, tot, steps, est = plan(work, cfg)
    if est > max_spend:
        raise RuntimeError(f"estimated ${est:.2f} > --max-spend ${max_spend}")
    state = load(state_p) if state_p.exists() else None
    if state:
        if state["config"] != cfg:
            raise RuntimeError("run folder exists with a different config; pick a new --name")
        if state["status"] == "completed":
            print("already completed:", state.get("checkpoint_path")); return state
    else:
        state = {"config": cfg, "mixture": summ, "total_tokens": tot, "steps": steps, "estimated_usd": round(est, 2),
                 "status": "running", "completed_steps": 0, "last_state_path": None, "last_state_step": 0}
        dump(rdir / "selection.json", [{"task": r["task"], "id": r["id"], "line": r["line"]} for r in rows])
    lock = rdir / "heartbeat"
    if lock.exists() and time.time() - lock.stat().st_mtime < 300 and client_factory is None:
        raise RuntimeError(f"{cfg['name']} looks like it is already running (heartbeat < 5 min old). "
                           "Wait, or delete runs/<name>/heartbeat if you are sure it is dead.")
    lock.write_text(str(time.time()))
    dump(state_p, state)

    import tinker
    if client_factory is None and not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY is not set")
    service = tinker.ServiceClient(display_name="sft-" + cfg["name"]) if client_factory is None else None
    # Resume point. Weights and optimizer state only survive in a saved training state, so any steps done after the
    # last saved state (or all steps, if none was saved yet) are redone from that state (or from scratch).
    total_steps = math.ceil(len(rows) / cfg["batch_size"])
    if state.get("final_state_path"):          # crashed after the final state was saved: only the sampler save is left
        resume_path, resume_step = state["final_state_path"], total_steps
    elif state["last_state_path"]:
        resume_path, resume_step = state["last_state_path"], state["last_state_step"]
    else:
        resume_path, resume_step = None, 0
    if state["completed_steps"] != resume_step:
        print(f"redoing steps {resume_step + 1}..{state['completed_steps']} (not covered by a saved state)", flush=True)
    state["completed_steps"] = resume_step
    if client_factory:
        client = client_factory(state)
    elif resume_path:
        print("resuming from", resume_path, "at step", resume_step, flush=True)
        client = service.create_training_client_from_state_with_optimizer(resume_path).result()
    else:
        client = service.create_lora_training_client(base_model=MODEL, rank=cfg["rank"], seed=cfg["seed"]).result()

    try:
        bs = batches_of(rows, cfg["batch_size"])
        start = state["completed_steps"]
        t0 = time.time()
        with (rdir / "metrics.jsonl").open("a", encoding="utf8") as log:
            for i in range(start, len(bs)):
                ds = [to_datum(r["messages"])[0] for r in bs[i]]
                lr = lr_at(i, len(bs), cfg["lr"], cfg["schedule"])
                fb = client.forward_backward(ds, loss_fn="cross_entropy")
                op = client.optim_step(tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
                out = fb.result(); op.result()
                nll = mean_nll(out, ds)
                log.write(json.dumps({"step": i + 1, "nll": nll, "lr": lr, "n": len(ds), "t": round(time.time())}) + "\n"); log.flush()
                state["completed_steps"] = i + 1
                lock.write_text(str(time.time()))
                if (i + 1) % save_every == 0 and i + 1 < len(bs):
                    state["last_state_path"] = client.save_state(name=f"{cfg['name']}-step{i+1}").result().path
                    state["last_state_step"] = i + 1
                    dump(state_p, state)
                if (i + 1) % 20 == 0 or i + 1 == len(bs):
                    rate = (time.time() - t0) / (i + 1 - start)
                    print(f"{cfg['name']} step {i+1}/{len(bs)} nll={nll:.4f} lr={lr:.2e} "
                          f"~{rate*(len(bs)-i-1)/60:.0f} min left", flush=True)
                    dump(state_p, state)
    except BaseException:
        lock.unlink(missing_ok=True); dump(state_p, state); raise
    if not state.get("final_state_path"):
        fs = client.save_state(name=f"{cfg['name']}-final-state").result().path
        state["final_state_path"] = fs; dump(state_p, state); print("final training state:", fs, flush=True)
    cp = client.save_weights_for_sampler(name=f"{cfg['name']}-final", ttl_seconds=None).result().path
    state.update(status="completed", checkpoint_path=cp)
    lock.unlink(missing_ok=True)
    dump(state_p, state)
    dump(rdir / "checkpoint_info.json", {"checkpoint_path": cp, "base_model": MODEL, "renderer_name": RENDERER,
                                         "training": cfg, "published": False})
    print("final checkpoint:", cp, flush=True)
    return state


# ---------------------------------------------------------------- eval / publish / report
def evaluate(work, name, repo, limit):
    rdir = Path(work) / "runs" / name; st = load(rdir / "run.json")
    if st.get("status") != "completed":
        raise RuntimeError("run not completed")
    out = rdir / ("eval_limit%d.json" % limit if limit else "eval_full.json")
    cmd = [sys.executable, "-m", "evaluation.eval_all", "--checkpoint_path", st["checkpoint_path"],
           "--base_model", MODEL, "--temperature", "0.0", "--top_p", "1.0", "--output_path", str(out.resolve())]
    if limit:
        cmd += ["--limit", str(limit)]
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")  # MBPP runs code with `python`
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    print(out.read_text()[:3000])

def publish(work, name):
    import tinker
    rdir = Path(work) / "runs" / name; st = load(rdir / "run.json")
    tinker.RestClient().publish_checkpoint_from_tinker_path(st["checkpoint_path"]).result()
    info = load(rdir / "checkpoint_info.json"); info["published"] = True; dump(rdir / "checkpoint_info.json", info)
    print("published", st["checkpoint_path"])

def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, prefix + k + "/"))
        elif isinstance(v, (int, float)):
            out[prefix + k] = v
    return out

def report(work):
    for rdir in sorted((Path(work) / "runs").glob("*")):
        st = load(rdir / "run.json") if (rdir / "run.json").exists() else {}
        line = {"run": rdir.name, "status": st.get("status"), "steps": f"{st.get('completed_steps')}/{st.get('steps')}",
                "mix": {t: v["rows"] for t, v in st.get("mixture", {}).items()}}
        for ev in sorted(rdir.glob("eval_*.json")):
            flat = _flatten(load(ev))
            line[ev.stem] = {k: round(v, 4) for k, v in flat.items()
                             if any(s in k.lower() for s in ("ifeval", "math", "mbpp")) and "stderr" not in k.lower()}
        print(json.dumps(line, ensure_ascii=False))


# ---------------------------------------------------------------- cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", type=Path, default=Path("sft_work"))
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare"); a.add_argument("--zip", type=Path, required=True)
    a.add_argument("--code-pool", type=int, default=20000); a.add_argument("--seed", type=int, default=42)
    a.add_argument("--skip-screen", action="store_true")
    for name in ("plan", "train"):
        a = sub.add_parser(name)
        a.add_argument("--name", required=True); a.add_argument("--seed", type=int, default=42)
        a.add_argument("--instruction-n", type=int, default=0, help="0 = all instruction rows")
        a.add_argument("--math-n", type=int, default=0, help="0 = all math rows")
        a.add_argument("--math-repeat", type=int, default=1); a.add_argument("--code-n", type=int, default=10000)
        a.add_argument("--batch-size", type=int, default=32); a.add_argument("--lr", type=float, default=2e-4)
        a.add_argument("--schedule", choices=["linear", "constant"], default="linear"); a.add_argument("--rank", type=int, default=32); a.add_argument("--epochs", type=int, default=1)
        if name == "train":
            a.add_argument("--execute", action="store_true", required=True)
            a.add_argument("--max-spend", type=float, required=True)
            a.add_argument("--save-every", type=int, default=100)
    a = sub.add_parser("eval"); a.add_argument("--name", required=True); a.add_argument("--repo", type=Path, required=True)
    a.add_argument("--limit", type=int, default=0)
    a = sub.add_parser("publish"); a.add_argument("--name", required=True); a.add_argument("--yes", action="store_true", required=True)
    sub.add_parser("report")
    args = p.parse_args()
    if args.cmd == "prepare":
        prepare(args.zip, args.work, args.code_pool, args.seed, args.skip_screen)
    elif args.cmd in ("plan", "train"):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
            raise ValueError("--name: letters, digits, _ and - only")
        cfg = run_cfg(args)
        plan(args.work, cfg) if args.cmd == "plan" else train(args.work, cfg, args.max_spend, args.save_every)
    elif args.cmd == "eval":
        evaluate(args.work, args.name, args.repo, args.limit)
    elif args.cmd == "publish":
        publish(args.work, args.name)
    elif args.cmd == "report":
        report(args.work)

if __name__ == "__main__":
    main()
