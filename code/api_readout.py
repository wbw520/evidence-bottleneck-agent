"""Read-out of a hosted reader through the OpenAI API: GPT-6.1 Sol (MODEL) on a stratified sample of 1,000 MentalBench evaluation accounts
(N_SUB), set G, versions O / Sd / Sg / Pi / C- / Pd. Conditions (--cond): `single`, the single prompt; `ceb`, the decision prompt over the EBA
notes of the local Qwen3.8-27B (EBA; named ceb in file and option names; notes file E14, check shown as marks); `ceb_self`, the same prompt
over notes the hosted reader wrote itself (agent_ceb.py --backend api). The single prompt is the one of common.py and the notes prompt
equals score_mcq.user_content(mode='agentB') (checked by `build` on the first 200 requests), so the text the hosted reader sees is
byte-identical to the local read-outs. GPT-6.1 Sol always reasons (the requests use the lowest effort, 'low') and returns no log-probs, so
the read-out is the answered letter: accuracy and flip rates, no log-odds (api_eval.py).
--dataset lingxi builds the same two conditions for the LingxiDiag 12-class cases (score_mcq_zh prompts, versions LX_VS). The numbers in
the paper (api_eval.py) are the MentalBench conditions `single` and `ceb`.
E-DAIC must never be sent to a hosted API (data-use agreement); the script has no E-DAIC option.

Sub-commands (the first argument):
  run      synchronous, concurrent requests, checkpointed per request (sync.jsonl) and resumable; writes scores/<version>.jsonl
  build    write requests.jsonl in the Batch API format and print request counts
  pilot    synchronous calls on a fixed random sample of --n requests: usage, parse rate, projected cost
  submit / collect / cancel   send requests.jsonl as an OpenAI batch, fetch its results into scores/<version>.jsonl, or cancel it
  python code/api_readout.py run --dataset mb --cond single --key-file <key file> [--workers 16]
  python code/api_readout.py run --dataset mb --cond ceb    --key-file <key file>
Outputs: OUT_ROOT/E010_api/mb_parents_1000.json (the sampled accounts) and OUT_ROOT/E010_api/<MODEL>/<dataset>/<cond>/.
--key-file is a text file with a line OPENAI_API_KEY=... (an `export ` prefix is allowed). The key is read into this process only; it is
never printed or written.
"""
import argparse, collections, io, json, os, random, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT_ROOT, SYSTEM, format_user, read_jsonl, write_jsonl, LETTERS

BASE = OUT_ROOT; OUT = f"{BASE}/E010_api"
MODEL = "gpt-6.1-sol"; EFFORT = "low"; MAX_TOKENS = 8192; SEED = 20261001; N_PARENTS = 1000
N_SUB = 1000; MB_VS = ("O", "Sd", "Sg", "Pi", "C-", "Pd")          # N_SUB = N_PARENTS: every sampled account is sent (mb_parents_1000.json); the label / irrelevant / criterion versions only; notes = the EBA notes (E014_eba_final)
E14 = f"{BASE}/E014_eba_final/mb/setG/qwen38_27b/notes.jsonl"
PRICE = {"in": 2.0, "out": 10.0, "batch": 0.5}     # USD per 1M tokens, standard tier at the time of the runs; Batch = 50 %
LX = f"{BASE}/E007_lingxi12/eval"; LX_VS = ("O", "Sd", "Sg", "Pi", "A+", "Ps", "C-", "Pd")


def mb_parents():
    """Stratified (by disorder code) random N_PARENTS of the evaluation accounts (the accounts with edited versions in E008_full/setG/cases.jsonl);
    fixed seed, saved once and reused."""
    p = f"{OUT}/mb_parents_{N_PARENTS}.json"
    if os.path.exists(p): return json.load(open(p))
    rows = read_jsonl(f"{BASE}/E008_full/setG/cases.jsonl"); par = sorted({r["parent_uid"] for r in rows if r["version"] != "O"})
    return _strat(rows, par, N_PARENTS, p)


def mb_parents_sub():
    """The accounts that are sent: a stratified N_SUB of the N_PARENTS of mb_parents() (same seed rule), saved once as mb_parents_<N_SUB>.json.
    With N_SUB = N_PARENTS these are all of them and the file is the one of mb_parents()."""
    p = f"{OUT}/mb_parents_{N_SUB}.json"
    if os.path.exists(p): return json.load(open(p))
    rows = read_jsonl(f"{BASE}/E008_full/setG/cases.jsonl"); return _strat(rows, mb_parents(), N_SUB, p)


def _strat(rows, par, n_pick, p):
    code = {r["parent_uid"]: r["code"] for r in rows}; by = collections.defaultdict(list)
    for u in par: by[code[u]].append(u)
    rng = random.Random(SEED); total = len(par); pick = []
    quota = {c: n_pick * len(us) / total for c, us in by.items()}; n = {c: int(q) for c, q in quota.items()}
    for c in sorted(quota, key=lambda c: -(quota[c] - n[c]))[:n_pick - sum(n.values())]: n[c] += 1     # largest remainder
    for c in sorted(by): pick += rng.sample(sorted(by[c]), n[c])
    os.makedirs(OUT, exist_ok=True); json.dump(sorted(pick), open(p, "w"), indent=0); return sorted(pick)


def items(dataset, cond):
    """(custom_id, case, system message, prompt) for every text of the condition; the messages are those of the local read-outs."""
    if dataset == "mb":
        keep = set(mb_parents_sub()); cases = [r for r in read_jsonl(f"{BASE}/E008_full/setG/cases.jsonl") if r["parent_uid"] in keep and r["version"] in MB_VS]
        if cond == "single": return [(c["uid"], c, SYSTEM, format_user(c)) for c in cases]
        from think_ceb import restyle                                                   # the EBA decision sees the marks only (no tallies, no reading rule)
        notes = {r["uid"]: r for r in read_jsonl(E14 if cond == "ceb" else f"{OUT}/{MODEL}/mb/ceb_self/notes.jsonl")}   # ceb_self: the hosted reader's own notes (agent_ceb --backend api)
        opts = lambda c: "\n".join(f"{k}. {c['options'][k]}" for k in LETTERS)       # = score_mcq.user_content(mode='agentB') (torch-free copy, checked in build)
        return [(c["uid"], c, SYSTEM, f"Extracted clinical facts:\n{notes[c['uid']]['facts']}\n\nCriteria check:\n{restyle(notes[c['uid']]['check'], 'marks')}\n\nOptions:\n{opts(c)}\n\nAnswer with the letter only.") for c in cases]
    import score_mcq_zh as Z                                                            # LingxiDiag 12-class, set-G criterion versions
    files = {v: (f"{LX}/setG/cases_{v}_mcq.jsonl" if v in ("C-", "Pd") else f"{LX}/cases_{v}_mcq.jsonl") for v in LX_VS}
    cases = [dict(c, parent_uid=c.get("parent_uid") or c["uid"].split("|")[0], version=c.get("version") or v) for v in LX_VS for c in read_jsonl(files[v])]
    if cond == "single": return [(c["uid"], c, Z.LANG["system"], Z.user_content(c, None, "single")) for c in cases]
    Z.NOTES["check_key"] = "check_marks"; notes = {r["uid"]: r for r in read_jsonl(f"{LX}/ceb/qwen38_27b/notes_all_nocheck.jsonl")}
    return [(c["uid"], c, Z.LANG["system"], Z.user_content(c, notes[c["uid"]], "agentB")) for c in cases]


def body(system, user):
    return {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "reasoning_effort": EFFORT, "max_completion_tokens": MAX_TOKENS}


def parse_letter(text, valid):
    t = (text or "").strip()
    m = re.match(r"^\W*([A-Z])\b", t)
    if m and m.group(1) in valid: return m.group(1)
    hits = [x for x in re.findall(r"\b([A-Z])\b", t) if x in valid]
    return hits[-1] if hits else None


def row(cid, case, resp):
    msg = resp["choices"][0]["message"].get("content") or ""; u = resp.get("usage", {}); valid = set(case["options"])
    pred = parse_letter(msg, valid); gold = case.get("gold_letters") or [case["gold"]]
    return {"uid": cid, "parent_uid": case["parent_uid"], "version": case["version"], "pred": pred, "gold": case["gold"], "gold_letters": gold,
            "correct": int(pred in gold), "answer": msg[:200], "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"), "finish_reason": resp["choices"][0].get("finish_reason"), "model": resp.get("model")}


def client(key_file):
    for line in open(os.path.expanduser(key_file)):
        line = line.strip()
        if line.startswith("export "): line = line[7:]
        if line.startswith("OPENAI_API_KEY="): os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip().strip("'\"")
    if not os.environ.get("OPENAI_API_KEY"): sys.exit("no OPENAI_API_KEY in the key file")
    from openai import OpenAI
    return OpenAI()


def cost(rows, batch):
    i = sum(r["prompt_tokens"] or 0 for r in rows); o = sum(r["completion_tokens"] or 0 for r in rows); f = PRICE["batch"] if batch else 1.0
    return i, o, (i * PRICE["in"] + o * PRICE["out"]) / 1e6 * f


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["build", "pilot", "submit", "collect", "run", "cancel"]); ap.add_argument("--dataset", required=True, choices=["mb", "lingxi"])
    ap.add_argument("--cond", required=True, choices=["single", "ceb", "ceb_self"]); ap.add_argument("--n", type=int, default=100); ap.add_argument("--key-file", default="")
    ap.add_argument("--workers", type=int, default=16, help="run: number of concurrent synchronous requests (standard price; a batch can take up to a day)")
    a = ap.parse_args(); D = f"{OUT}/{MODEL}/{a.dataset}/{a.cond}"; os.makedirs(D, exist_ok=True); req = f"{D}/requests.jsonl"
    its = items(a.dataset, a.cond); case_of = {cid: c for cid, c, _, _ in its}
    if a.cmd == "build":
        if a.dataset == "mb" and a.cond == "ceb":                                         # the torch-free copy must equal the builder of the local read-out
            import score_mcq as S; from think_ceb import restyle
            notes = {r["uid"]: r for r in read_jsonl(E14)}
            for cid, c, _, u in its[:200]: assert u == S.user_content(c, {"facts": notes[cid]["facts"], "check": restyle(notes[cid]["check"], "marks")}, "agentB"), cid
        with open(req, "w") as f:
            for cid, c, s, u in its: f.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": body(s, u)}, ensure_ascii=False) + "\n")
        n_chars = sum(len(s) + len(u) for _, _, s, u in its)
        print(f"build {a.dataset}/{a.cond}: {len(its)} requests, {len({c['parent_uid'] for c in case_of.values()})} parents, versions "
              f"{dict(collections.Counter(c['version'] for c in case_of.values()))}, {n_chars / len(its):.0f} chars per prompt, {os.path.getsize(req) / 1e6:.1f} MB -> {req}")
        return
    cl = client(a.key_file)
    if a.cmd == "pilot":                                                                  # synchronous calls on a fixed random sample: usage, parse rate
        rng = random.Random(SEED); sample = rng.sample(its, min(a.n, len(its))); out = []
        for cid, c, s, u in sample:
            r = cl.chat.completions.create(**body(s, u)).model_dump(); out.append(row(cid, c, r))
        write_jsonl(f"{D}/pilot.jsonl", out); i, o, usd = cost(out, batch=False)
        bad = sum(r["pred"] is None for r in out); cut = sum(r["finish_reason"] == "length" for r in out)
        rt = [r["reasoning_tokens"] or 0 for r in out]; scale = len(its) / len(out)
        print(f"pilot {a.dataset}/{a.cond}: n={len(out)} accuracy {sum(r['correct'] for r in out) / len(out):.3f} unparsed {bad} truncated {cut}")
        print(f"  tokens per call: in {i / len(out):.0f}, out {o / len(out):.0f} (reasoning mean {sum(rt) / len(rt):.0f}, max {max(rt)}); pilot cost ${usd:.2f}")
        print(f"  projected full run ({len(its)} calls): standard ${usd * scale:.0f}, batch ${usd * scale * PRICE['batch']:.0f}")
        return
    if a.cmd == "cancel":                                                                 # a submitted batch is cancelled (its finished requests are billed, nothing else)
        st = f"{D}/batch.json"
        if not os.path.exists(st): sys.exit("nothing submitted")
        b = cl.batches.cancel(json.load(open(st))["id"]); print(f"cancel {b.id}: {b.status}"); os.replace(st, f"{D}/batch_cancelled.json"); return
    if a.cmd == "run":                                                                    # synchronous, concurrent, checkpointed per request (sync.jsonl), resumable
        from concurrent.futures import ThreadPoolExecutor
        ck = f"{D}/sync.jsonl"; have = {r["uid"] for r in map(json.loads, open(ck)) if "error" not in r} if os.path.exists(ck) else set()   # a failed request (e.g. HTTP 429) is retried on the next run
        todo = [(cid, c, s_, u) for cid, c, s_, u in its if cid not in have]; print(f"run {a.dataset}/{a.cond}: {len(have)} done, {len(todo)} to go", flush=True)
        def one(job):
            cid, c, s_, u = job
            for k in range(6):
                try: return row(cid, c, cl.chat.completions.create(**body(s_, u)).model_dump())
                except Exception as e:
                    time.sleep(2 ** k); err = e
            return {"uid": cid, "parent_uid": c["parent_uid"], "version": c["version"], "pred": None, "error": str(err)[:200]}
        with open(ck, "a") as f, ThreadPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(one, todo), 1):
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
                if i % 200 == 0: print(f"  {i}/{len(todo)}", flush=True)
        allr = [json.loads(l) for l in open(ck)]; good = [r for r in allr if r.get("pred") is not None or "error" not in r]
        out = collections.defaultdict(list)
        for r in good: out[r["version"]].append(r)
        for v, rs in out.items(): write_jsonl(f"{D}/scores/{v}.jsonl", sorted(rs, key=lambda r: r["uid"]))
        i, o, usd = cost([r for r in good if "prompt_tokens" in r], batch=False)
        print(f"run done: {len(good)}/{len(its)} answered, errors {sum('error' in r for r in allr)}, unparsed {sum(r.get('pred') is None and 'error' not in r for r in allr)}; tokens in {i} out {o}; cost ~${usd:.2f}")
        return
    if a.cmd == "submit":
        st = f"{D}/batch.json"
        if os.path.exists(st): sys.exit(f"already submitted: {json.load(open(st))['id']}")
        fobj = cl.files.create(file=open(req, "rb"), purpose="batch")
        b = cl.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions", completion_window="24h", metadata={"study": "evidence-bottleneck-agent", "part": f"{a.dataset}-{a.cond}"})
        json.dump({"id": b.id, "input_file_id": fobj.id, "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}, open(st, "w")); print(f"submitted {b.id} ({len(its)} requests)"); return
    if a.cmd == "collect":
        st = json.load(open(f"{D}/batch.json")); b = cl.batches.retrieve(st["id"])
        print(f"batch {b.id}: {b.status} {b.request_counts}")
        if b.status != "completed": return
        raw = cl.files.content(b.output_file_id).text; open(f"{D}/batch_output.jsonl", "w").write(raw)
        if b.error_file_id: open(f"{D}/batch_errors.jsonl", "w").write(cl.files.content(b.error_file_id).text)
        out = collections.defaultdict(list); n = 0
        for line in raw.splitlines():
            x = json.loads(line)
            if x.get("response") and x["response"].get("status_code") == 200: r = row(x["custom_id"], case_of[x["custom_id"]], x["response"]["body"]); out[r["version"]].append(r); n += 1
        for v, rs in out.items(): write_jsonl(f"{D}/scores/{v}.jsonl", sorted(rs, key=lambda r: r["uid"]))
        allr = [r for rs in out.values() for r in rs]; i, o, usd = cost(allr, batch=True)
        print(f"collected {n}/{len(its)}; unparsed {sum(r['pred'] is None for r in allr)}; tokens in {i} out {o}; cost ~${usd:.0f}")


if __name__ == "__main__":
    main()
