"""Letter read-out with vLLM, for a reader that is served through vLLM instead of the transformers path of score_mcq.py (gpt-oss-120b).
The prompt CONTENT is the single prompt (common.SYSTEM + common.format_user, as score_mcq.build_prompt in 'single' mode; with --prompt-style
zh / en the LingxiDiag / E-DAIC prompt of score_mcq_zh.py); only the model's own message encoding differs:
  --encoding chat_template  the model's own chat template (gpt-oss-120b: harmony format). --assistant-prefill opens the assistant turn
                            directly in the final-answer channel ('<|channel|>final<|message|>'), i.e. no reasoning, as
                            enable_thinking=False for the other readers; --template-kwargs passes template options as JSON (gpt-oss:
                            reasoning_effort).
  --encoding dsv4           (the default) for a model that ships a message encoder instead of a Jinja template
                            (<model path>/encoding/encoding_dsv4.py; thinking_mode='chat' = thinking closed).
With --aux the reader sees the notes of the evidence record instead of the account (the read-out of EBA; EBA is named ceb in file and option names).
Read-out = exact next-token log-probability of each option letter, summed over its single-token encodings ('A', ' A'), obtained as the prompt
log-prob of the letter appended to the prompt (full vocabulary, no top-k truncation); prefix caching makes the appended variants cheap.
All versions of a case are scored in ONE job with ONE configuration. Output rows have the fields of score_mcq.py.
  python code/score_mcq_vllm.py --model-path <model directory or hub id> --name gpt_oss_120b --tp 1 --encoding chat_template
         --assistant-prefill '<|channel|>final<|message|>' --cases a.jsonl,b.jsonl --out oa.jsonl,ob.jsonl [--limit N]
"""
import argparse, hashlib, importlib.util, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import LETTERS, SYSTEM, format_user, read_jsonl, write_jsonl, write_manifest


def load_encoder(path):
    spec = importlib.util.spec_from_file_location("encoding_dsv4", os.path.join(path, "encoding", "encoding_dsv4.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.encode_messages


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model-path", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True); ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--skip-existing", action="store_true"); ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--encoding", default="dsv4", choices=["dsv4", "chat_template"]); ap.add_argument("--assistant-prefill", default="")
    ap.add_argument("--template-kwargs", default="{}"); ap.add_argument("--kv-cache-dtype", default="fp8")
    ap.add_argument("--fast", action="store_true", help="one request per case with SamplingParams(logprob_token_ids=letter ids) instead of one prompt_logprobs request per letter variant")
    ap.add_argument("--check-key", default="check", help="--aux with --prompt-style zh / en: which notes field is shown as the criteria check")
    ap.add_argument("--aux", default="", help="EBA read-out: notes file; the prompt shows the notes (facts + criteria check) instead of the account, as user_content(mode='agentB') of score_mcq / score_mcq_zh")
    ap.add_argument("--keep-parents", default="", help="json list of parent uids to keep (subsample)")
    ap.add_argument("--prompt-style", default="mentalbench", choices=["mentalbench", "zh", "en"],
                    help="mentalbench = common.SYSTEM/format_user (A-D); zh / en = the LingxiDiag / E-DAIC single prompt of score_mcq_zh (letters from the case)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from transformers import AutoTokenizer
    import json as _json
    encode = load_encoder(a.model_path) if a.encoding == "dsv4" else None
    tok = AutoTokenizer.from_pretrained(a.model_path, trust_remote_code=True)
    lids = {}
    def ids_of(L):
        if L not in lids:
            lids[L] = sorted({e[0] for s in (L, " " + L) for e in [tok.encode(s, add_special_tokens=False)] if len(e) == 1})
            assert lids[L], f"no single-token encoding for {L}"
        return lids[L]
    if a.prompt_style != "mentalbench":
        import score_mcq_zh as Z
        if a.prompt_style == "en": Z.LANG.update(system=Z.EN["system"], ask=Z.EN["ask"], case=Z.EN["case"], options=Z.EN["options"])
    aux = {r["uid"]: r for r in read_jsonl(a.aux)} if a.aux else {}
    if a.aux and a.prompt_style == "mentalbench":
        import score_mcq as S
    if a.aux and a.prompt_style != "mentalbench": Z.NOTES["check_key"] = a.check_key
    if a.aux and a.prompt_style == "en": Z.NOTES.update(facts=Z.EN["facts"], check=Z.EN["check"])
    keep = set(__import__("json").load(open(a.keep_parents))) if a.keep_parents else None
    letters = lambda c: list(c["options"]) if a.prompt_style != "mentalbench" else list(LETTERS)
    llm = LLM(model=a.model_path, tensor_parallel_size=a.tp, trust_remote_code=True, kv_cache_dtype=a.kv_cache_dtype, **({"block_size": 256} if a.encoding == "dsv4" else {}),
              max_model_len=a.max_model_len, enable_prefix_caching=True, gpu_memory_utilization=0.90, seed=20260918)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)

    def prompt_ids(c):
        msgs = ([{"role": "system", "content": SYSTEM}, {"role": "user", "content": S.user_content(c, aux[c["uid"]], "agentB") if a.aux else format_user(c)}] if a.prompt_style == "mentalbench"
                else [{"role": "system", "content": Z.LANG["system"]}, {"role": "user", "content": Z.user_content(c, aux[c["uid"]], "agentB") if a.aux else Z.user_content(c, None, "single")}])
        if encode: text = encode(msgs, thinking_mode="chat")
        else: text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **_json.loads(a.template_kwargs)) + a.assistant_prefill
        return text, tok.encode(text, add_special_tokens=False)

    for cf, of in zip(a.cases.split(","), a.out.split(",")):
        if a.skip_existing and os.path.exists(of): print(f"skip (exists): {of}", flush=True); continue
        cases = [c for c in read_jsonl(cf) if (keep is None or c.get("parent_uid", c["uid"].split("|")[0]) in keep) and (not a.aux or c["uid"] in aux)][: a.limit or None]; t0 = time.time()
        enc = [prompt_ids(c) for c in cases]; raw = [{L: [] for L in letters(c)} for c in cases]
        if a.fast:
            sps = [SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=sorted({t for L in letters(c) for t in ids_of(L)})) for c in cases]
            res = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, ids in enc], sps, use_tqdm=False)
            for i, r in enumerate(res):
                d = r.outputs[0].logprobs[0]
                for L in letters(cases[i]):
                    for t in ids_of(L): raw[i][L].append(d[t].logprob)
        else:
            reqs, where = [], []
            for i, (_, ids) in enumerate(enc):
                for L in letters(cases[i]):
                    for t in ids_of(L): reqs.append(TokensPrompt(prompt_token_ids=ids + [t])); where.append((i, L, t))
            res = llm.generate(reqs, sp, use_tqdm=False)
            for (i, L, t), r in zip(where, res):
                raw[i][L].append(r.prompt_logprobs[-1][t].logprob)
        out = []
        for i, c in enumerate(cases):
            Ls = letters(c); lp = {L: (lambda v: max(v) + math.log(sum(math.exp(x - max(v)) for x in v)))(raw[i][L]) for L in Ls}
            z = math.log(sum(math.exp(v) for v in lp.values())); dist = {L: math.exp(lp[L] - z) for L in Ls}
            pred = max(Ls, key=lambda L: dist[L]); gold = c.get("gold_letters") or [c["gold"]]
            out.append({"uid": c["uid"], "parent_uid": c.get("parent_uid"), "version": c.get("version"), "code": c.get("code"), "generator": c.get("generator"), "gold": c["gold"], "pred": pred,
                        "gold_letters": gold, "correct": int(pred in gold), "p_gold": sum(dist[g] for g in gold), "dist": dist, "logp": lp, "letter_mass": math.exp(z),
                        "mode": "agentB" if a.aux else "single", "readout": "vllm logprob_token_ids of the next token" if a.fast else "vllm prompt_logprobs of the appended letter", "prompt_sha1": hashlib.sha1(enc[i][0].encode()).hexdigest()[:12]})
        out.sort(key=lambda r: r["uid"]); write_jsonl(of, out)
        write_manifest(os.path.dirname(of), "score_mcq_vllm:" + os.path.basename(of), vars(a), model=a.model_path,
                       extra={"engine": "vllm", "tp": a.tp, "kv_cache_dtype": a.kv_cache_dtype, "encoding": a.encoding, "example_prompt": enc[0][0] if enc else None})
        acc = sum(r["correct"] for r in out) / len(out)
        print(f"model={a.name} file={os.path.basename(of)} n={len(out)} accuracy={acc:.4f} mean_letter_mass={sum(r['letter_mass'] for r in out)/len(out):.4f} seconds={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
