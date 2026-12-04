"""Shared helpers: paths, the reader registry, the single-prompt format, JSONL I/O and checkpointed generation."""
import csv, json, os, re

# Locations. Every script reads and writes below these four roots; set the environment variables to move them.
PROJECT_ROOT = os.environ.get("EBA_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("EBA_DATA") or os.path.join(PROJECT_ROOT, "data")            # datasets (not distributed)
OUT_ROOT = os.environ.get("EBA_OUT") or os.path.join(PROJECT_ROOT, "outputs")           # cases, edits, notes, score files
RESULTS_ROOT = os.environ.get("EBA_RESULTS") or os.path.join(PROJECT_ROOT, "results")   # aggregate JSON, tables, figures
LETTERS = ["A", "B", "C", "D"]

# Readers: key -> Hugging Face hub id (a local directory also works; "local:<glob>" picks the last match).
# gpt-oss-120b is served through vLLM (scripts/run_gptoss_single.sh) and is not loaded from this registry.
ASSESSED_MODELS = {
    "phi4":       "microsoft/phi-4",
    "granite":    "ibm-granite/granite-3.3-8b-instruct",
    "falcon3":    "tiiuae/Falcon3-7B-Instruct",
    "qwen35":     "Qwen/Qwen3.5-9B",
    "qwen38_27b": "Qwen/Qwen3.8-27B",
    "gemma4_e4b": "google/gemma-4-E4B-it",
    "gemma4_12b": "google/gemma-4-12b-it",
    "gemma4_31b": "google/gemma-4-31B-it",
    "llama31":    "meta-llama/Llama-3.1-8B-Instruct",
}
# With the default sdpa attention, Gemma-4-12B gives numerically unstable read-outs (for 2-3% of inputs the option letters get
# near-zero probability, a different subset for every batch shape). Gemma-family readers are therefore always scored with eager attention.
ATTN_IMPL = {"gemma4_e4b": "eager", "gemma4_12b": "eager", "gemma4_31b": "eager"}
MULTI_GPU = {"qwen38_27b", "gemma4_31b"}          # more than 48 GB in bf16: sharded with accelerate when one card is too small
FAMILY = {"phi4": "phi", "granite": "granite", "falcon3": "falcon", "llama31": "llama",
          "qwen35": "qwen", "qwen38_27b": "qwen", "gemma4_e4b": "gemma", "gemma4_12b": "gemma", "gemma4_31b": "gemma"}
PRIMARY_SETS = {"qwen": ["G"], "gemma": ["Q"]}     # default: ["G", "Q"]


def resolve_model(key):
    import glob
    name = ASSESSED_MODELS.get(key, key)
    if name.startswith("local:"):
        hits = sorted(glob.glob(name[6:]))
        if not hits:
            raise FileNotFoundError(name[6:])
        return hits[-1]
    return name


SYSTEM = ("You are assisting with a psychiatric diagnostic reasoning benchmark. Read the case and choose the single "
          "best DSM-5 diagnosis from the options. Answer with the letter only.")


# Thinking switches differ by chat template: Qwen3.5/3.8 and Gemma-4 use `enable_thinking`, Granite uses `thinking`; the other
# readers have no thinking mode. Both names are always passed; unknown names are ignored by Jinja.
# End-of-thinking markers in the raw thinking-mode output. Qwen: "...reasoning\n</think>\n\nD"; Gemma-4: "<|channel>thought\n...<channel|>D".
THINK_END = {"qwen35": "</think>\n\n", "qwen38_27b": "</think>\n\n",
             "gemma4_e4b": "<channel|>", "gemma4_12b": "<channel|>", "gemma4_31b": "<channel|>"}


def chat_prompt(tok, model_key, msgs, thinking=False, prefill=""):
    kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=thinking, thinking=thinking)
    try:
        p = tok.apply_chat_template(msgs, **kw)
    except Exception:                                   # templates without a system role
        if msgs and msgs[0]["role"] == "system":
            msgs = [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]
        p = tok.apply_chat_template(msgs, **kw)
    return p + prefill


def load_mentalbench(case_type="type2"):
    csv.field_size_limit(10 ** 9)
    path = os.path.join(DATA_ROOT, "mentalbench", "mentalbench.csv")
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["type"] != case_type:
                continue
            opts = dict(re.findall(r"(?m)^\s*([A-D])\.\s*(.+?)\s*$", r["option"]))
            gold = r["answer"].strip()[:1]
            if set(opts) != set(LETTERS) or gold not in LETTERS:
                continue
            rows.append({"uid": f'{r["type"]}-{r["code"]}-{r["model"]}-{r["id"]}', "code": r["code"],
                         "generator": r["model"], "question": r["question"].strip(), "options": opts, "gold": gold})
    return rows


def format_user(case):
    opts = "\n".join(f"{k}. {case['options'][k]}" for k in LETTERS)
    return f"Case:\n{case['question']}\n\nOptions:\n{opts}\n\nAnswer with the letter only."


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_manifest(outdir, step, args, model=None, extra=None):
    """Append one provenance record per run to <outdir>/manifest.jsonl: what ran, with which code, model snapshot, host and time."""
    import datetime, socket, subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    git = lambda *c: subprocess.run(["git", "-C", here, *c], capture_output=True, text=True).stdout.strip()
    rec = {"step": step, "time": datetime.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "code_commit": git("rev-parse", "--short", "HEAD"),
           "code_dirty": bool(git("status", "--porcelain")), "model_path": model, "args": {k: v for k, v in args.items()}, **(extra or {})}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "manifest.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def read_jsonl_tolerant(path):
    """read_jsonl that drops a truncated last line (a process killed while appending)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            try: rows.append(json.loads(l))
            except ValueError: pass
    return rows


def generate_ckpt(llm, model, prompts, sp, path, chunk=2048):
    """llm.generate with a replay file, so that an interrupted job can resume. The prompts are generated in chunks; after every
    chunk the outputs are appended to `path` (key = sha1 of model | sampling parameters | prompt). A re-run of the same call replays the prompts
    already answered from the file and generates only the rest, so a killed job loses at most one chunk. Returns (texts, token log-probs) aligned
    with `prompts`; the log-probs are None unless the sampling parameters request them. Identical prompts within one call are generated once.
    The caller removes the file once its step has written its final output."""
    import hashlib
    done = {}
    if os.path.exists(path) and os.path.getsize(path):
        for r in read_jsonl_tolerant(path): done[r["key"]] = (r["text"], r.get("lp"))
        with open(path, "rb+") as f:                      # a kill during the append can leave a half line: end it, or the next record is lost too
            f.seek(-1, 2)
            if f.read(1) != b"\n": f.write(b"\n")
    keys = [hashlib.sha1(f"{model}\x1f{sp!r}\x1f{p}".encode("utf-8")).hexdigest() for p in prompts]
    todo, seen = [], set(); replayed = sum(k in done for k in keys)
    for k, p in zip(keys, prompts):
        if k not in done and k not in seen: todo.append((k, p)); seen.add(k)
    if replayed: print(f"[ckpt] {os.path.basename(path)}: {replayed} of {len(keys)} prompts replayed, {len(todo)} to generate", flush=True)
    want_lp = getattr(sp, "logprobs", None) is not None
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]; res = llm.generate([p for _, p in part], sp)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for (k, _), o in zip(part, res):
                rec = (o.outputs[0].text, token_logprobs(o.outputs[0]) if want_lp else None); done[k] = rec
                f.write(json.dumps({"key": k, "text": rec[0], "lp": rec[1]}, ensure_ascii=False) + "\n")
        if len(todo) > chunk: print(f"[ckpt] {os.path.basename(path)}: {min(i + chunk, len(todo))}/{len(todo)} prompts saved", flush=True)
    return [done[k][0] for k in keys], [done[k][1] for k in keys]


def token_logprobs(out):
    """[[token text, log-prob], ...] for every token of one vLLM completion (the sampled token only - never the full vocabulary)."""
    res = []
    for tid, d in zip(out.token_ids, out.logprobs or []):
        lp = d.get(tid)
        res.append([getattr(lp, "decoded_token", None) or str(tid), round(float(lp.logprob), 4) if lp is not None else None])
    return res
