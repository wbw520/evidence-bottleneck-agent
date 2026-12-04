"""Letter read-out of the 4-option MentalBench cases with an open-weight reader: next-token log-probabilities of the option letters A-D.

Deterministic (no sampling). Modes: single (the single prompt: account and options), agentB (the notes of --aux instead of the account),
agentS (account and notes), think (single prompt with the reader's own reasoning from --aux pre-filled).
Output: one JSON line per case with the raw letter log-probs, the distribution renormalised over the four letters, prediction and
correctness, and (a record only) the reader's greedy answer text.
Usage: python code/score_mcq.py --model phi4 --cases <jsonl or 'mentalbench:type2'> --out <jsonl> [--limit N]
       several comma-separated files in --cases / --out are scored with one model load.
"""
import argparse, hashlib, math, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ASSESSED_MODELS, ATTN_IMPL, LETTERS, MULTI_GPU, SYSTEM, chat_prompt, format_user, load_mentalbench, read_jsonl, resolve_model, write_jsonl, write_manifest


def letter_token_ids(tok):
    """All single-token encodings of each letter (with and without a leading space); their probabilities are summed."""
    ids = {}
    for L in LETTERS:
        cand = set()
        for s in (L, " " + L):
            enc = tok.encode(s, add_special_tokens=False)
            if len(enc) == 1:
                cand.add(enc[0])
        if not cand:
            raise RuntimeError(f"no single-token encoding for option letter {L}")
        ids[L] = sorted(cand)
    return ids


def user_content(case, aux=None, mode="single"):
    """single: the single prompt. agentS: account + the agent's own notes. agentB: notes only."""
    if mode in ("single", "think"):
        return format_user(case)
    opts = "\n".join(f"{k}. {case['options'][k]}" for k in LETTERS)
    notes = f"Extracted clinical facts:\n{aux['facts']}\n\nCriteria check:\n{aux['check']}"
    head = f"Case:\n{case['question']}\n\n" if mode == "agentS" else ""
    return f"{head}{notes}\n\nOptions:\n{opts}\n\nAnswer with the letter only."


BASE = {"instruction": "", "crit": None, "code_of": {}}    # comparison baselines (--instruction, --criteria); the defaults leave the single prompt unchanged


def criteria_block(case):
    if not BASE["crit"]: return ""
    rows = []
    for L in LETTERS:
        code = BASE["code_of"].get(case["options"][L]); d = BASE["crit"].get(code)
        if d: rows.append(f"{L}. {case['options'][L]}\n" + "\n".join(f"  - {c.get('dsm_requirement') or c['text']}" for c in d["criteria"]))
    return "Diagnostic criteria of each option (judge against these criteria):\n" + "\n".join(rows) + "\n\n" if rows else ""


def build_prompt(tok, case, aux=None, mode="single", model_key=None):
    content = user_content(case, aux, mode)
    if BASE["crit"] and mode in ("single", "think"): content = content.replace("\n\nOptions:\n", "\n\n" + criteria_block(case) + "Options:\n", 1)
    SYSTEM_ = SYSTEM + (" " + BASE["instruction"] if BASE["instruction"] else "")
    if mode == "think":                                   # thinking ON, the model's own reasoning (stage 1) is pre-filled up to its end marker
        return chat_prompt(tok, model_key, [{"role": "system", "content": SYSTEM_}, {"role": "user", "content": content}],
                           thinking=True, prefill=aux["thinking"])
    msgs = [{"role": "system", "content": SYSTEM_}, {"role": "user", "content": content}]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kwargs)
    except TypeError:
        return tok.apply_chat_template(msgs, **kwargs)
    except Exception:  # templates without a system role
        msgs = [{"role": "user", "content": SYSTEM_ + "\n\n" + content}]
        return tok.apply_chat_template(msgs, **kwargs)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true", help="with several files: do not score a file whose output already exists (restart after an interruption)")
    ap.add_argument("--batch-size", type=int, default=1, help="batch size of the READ-OUT pass; 1 = no padding (default, used for every reported score)")
    ap.add_argument("--gen-batch-size", type=int, default=8, help="batch size of the text-generation pass (a record only)")
    ap.add_argument("--mode", default="single", choices=["single", "agentS", "agentB", "think"])
    ap.add_argument("--aux", default=None, help="jsonl keyed by uid, required for every mode except single: notes (facts, check) for agentS / agentB, the reasoning text (thinking) for think")
    ap.add_argument("--gen-tokens", type=int, default=24, help="also generate the model's actual answer text (greedy) and store it with its token log-probs; 0 = off")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                    help="auto = bf16 where the GPU supports it, else fp16. One model must use ONE dtype for all versions of a case.")
    ap.add_argument("--instruction", default="", help="comparison baseline: a sentence appended to the system prompt")
    ap.add_argument("--criteria", default="", help="comparison baseline: dsm5_checklist.json; each option's required criteria are listed before the options")
    ap.add_argument("--names-from", default="", help="with --criteria: cases file mapping option names to disorder codes")
    a = ap.parse_args()
    BASE["instruction"] = a.instruction
    if a.criteria:
        import json as _j; BASE["crit"] = _j.load(open(a.criteria))["disorders"]; BASE["code_of"] = {c["options"][c["gold"]]: c["code"] for c in read_jsonl(a.names_from)}

    name = resolve_model(a.model)
    case_files, out_files = a.cases.split(","), a.out.split(",")      # several files = the model is loaded ONCE and scores them one after the other
    assert len(case_files) == len(out_files), "--cases and --out must list the same number of files"
    aux = {r["uid"]: r for r in read_jsonl(a.aux)} if a.aux else {}
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
             "auto": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16}[a.dtype]
    attn = {"attn_implementation": ATTN_IMPL[a.model]} if a.model in ATTN_IMPL else {}
    if a.model in MULTI_GPU and torch.cuda.device_count() > 1:   # shard across the visible GPUs (needs accelerate);
                                                                  # with ONE visible GPU the model is simply loaded on it
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto", trust_remote_code=False, **attn).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, trust_remote_code=False, **attn).to("cuda").eval()
    lids = letter_token_ids(tok)

    for a.cases, a.out in zip(case_files, out_files):
        if a.skip_existing and os.path.exists(a.out):
            print(f"skip (exists): {a.out}", flush=True); continue
        cases = load_mentalbench(a.cases.split(":", 1)[1]) if a.cases.startswith("mentalbench:") else read_jsonl(a.cases)
        if a.limit:
            cases = cases[:a.limit]
        if a.mode != "single":
            cases = [c for c in cases if c["uid"] in aux]
        t0, out = time.time(), []
        dev_ = next(model.parameters()).device
        order = sorted(range(len(cases)), key=lambda i: len(cases[i]["question"]) + len(str(aux.get(cases[i]["uid"], ""))))  # length-bucketed
        prompt_of = {i: build_prompt(tok, cases[i], aux.get(cases[i]["uid"]), a.mode, a.model) for i in order}
        stop_ids = {tok.eos_token_id, tok.pad_token_id}
        ge = getattr(model.generation_config, "eos_token_id", None)
        stop_ids |= set(ge if isinstance(ge, list) else [ge]); stop_ids.discard(None)

        # ---- pass 1: the READ-OUT. Default batch size 1 = no padding at all. Measured on original cases: the same input scored in a
        # padded batch of 8 differs from the unpadded score by 0.05-0.25 log-odds (median), up to 2.1.
        readout = {}
        for b in range(0, len(order), a.batch_size):
            idx = order[b:b + a.batch_size]
            enc = tok([prompt_of[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev_)
            logp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1); top = torch.topk(logp, 20, dim=-1)
            for row, i in enumerate(idx):
                readout[i] = ({L: torch.logsumexp(logp[row, lids[L]], dim=0).item() for L in LETTERS},
                              [[tok.decode(int(t_)), round(float(v_), 4)] for t_, v_ in zip(top.indices[row], top.values[row])])

        # ---- pass 2: what the model actually SAYS (greedy), batched for speed; a record only, never part of any statistic
        gen_text, gen_lp = {}, {}
        if a.gen_tokens:
            for b in range(0, len(order), a.gen_batch_size):
                idx = order[b:b + a.gen_batch_size]
                enc = tok([prompt_of[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev_)
                g = model.generate(**enc, max_new_tokens=a.gen_tokens, do_sample=False, output_scores=True, return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
                new = g.sequences[:, enc["input_ids"].shape[1]:]
                steps = torch.stack([torch.log_softmax(s.float(), -1) for s in g.scores], 1)             # batch x steps x vocab (not stored)
                chosen = steps.gather(2, new[:, :steps.shape[1]].unsqueeze(-1)).squeeze(-1)
                for row, i in enumerate(idx):
                    keep = []
                    for t_, l_ in zip(new[row].tolist(), chosen[row].tolist()):
                        keep.append((t_, l_))
                        if t_ in stop_ids:                    # keep the end-of-turn token itself, drop the padding after it
                            break
                    gen_text[i] = tok.decode([t_ for t_, _ in keep], skip_special_tokens=False)
                    gen_lp[i] = [[tok.decode([t_]), round(l_, 4)] for t_, l_ in keep]

        for i in order:
            raw, top20 = readout[i]
            z = math.log(sum(math.exp(v) for v in raw.values()))
            dist = {L: math.exp(raw[L] - z) for L in LETTERS}              # renormalised over the four letters
            pred = max(LETTERS, key=lambda L: dist[L])
            c = cases[i]
            out.append({"uid": c["uid"], "code": c["code"], "generator": c.get("generator"), "gold": c["gold"],
                        "pred": pred, "correct": int(pred == c["gold"]), "p_gold": dist[c["gold"]], "dist": dist,
                        "logp": raw,   # raw next-token log-probs per letter: probabilities saturate, log-odds do not
                        "letter_mass": math.exp(z), "mode": a.mode, "readout_batch_size": a.batch_size,
                        "top20_first_token": top20, "generated_text": gen_text.get(i), "generated_token_logprobs": gen_lp.get(i),
                        "prompt_sha1": hashlib.sha1(prompt_of[i].encode()).hexdigest()[:12],
                        "truncated": bool(aux.get(c["uid"], {}).get("truncated", False))})
        out.sort(key=lambda r: r["uid"])
        write_jsonl(a.out, out)
        write_manifest(os.path.dirname(a.out), "score_mcq:" + os.path.basename(a.out), vars(a), model=name,
                       extra={"dtype": str(dtype), "attn": attn.get("attn_implementation", "default"), "gpu": torch.cuda.get_device_name(0),
                              "example_prompt": build_prompt(tok, cases[0], aux.get(cases[0]["uid"]), a.mode, a.model) if cases else None})
        acc = sum(r["correct"] for r in out) / len(out)
        print(f"model={name} n={len(out)} accuracy={acc:.4f} mean_p_gold={sum(r['p_gold'] for r in out)/len(out):.4f} "
              f"mean_letter_mass={sum(r['letter_mass'] for r in out)/len(out):.4f} seconds={time.time()-t0:.0f} "
              f"dtype={str(dtype).split('.')[-1]} attn={attn.get('attn_implementation', 'default')} gpu={torch.cuda.get_device_name(0).replace(' ', '_')} out={a.out}", flush=True)


if __name__ == "__main__":
    main()
