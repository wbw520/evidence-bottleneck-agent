"""Decision read-out of the Evidence-Bottleneck Agent (EBA; named ceb in file and option names), with an optional counterfactual audit.

Decision the decision is read out from the notes only (evidence table + criterion check; the account is withheld) with the same unpadded
         next-token read-out as the single prompt (score_mcq.py): the log-probability of every option letter. The EBA decision step is
         think_ceb.py followed by  score_ceb.py --think --check-style marks  (the reasoning is pre-filled, the check is shown as marks).
         The script-computed criterion score of each candidate (agent_ceb.symbolic_score) is copied next to the log-probs
         ('symbolic_score'); the decision does not use it.
--audit  optional. The notes are a set of items, so removing one is a clean counterfactual (no broken sentence, no placebo needed) and
         costs one forward pass, no generation:
         (a) criterion attribution: for every criterion of the chosen diagnosis that the check marked MET, its evidence items are taken
             out and the mark is set to NOT STATED; the drop of the chosen option's log-odds is that criterion's attribution - an
             explanation that is faithful by construction, unlike a generated rationale;
         (b) randomised evidence smoothing: K variants in which every item that NO criterion cites is dropped with probability 1/2; the
             mean log-prob over the variants is the smoothed decision, the share of variants that keep the answer its stability;
         (c) evidence_dependence = largest criterion attribution; stability as in (b). Both are stored in the row ('audit').
Inputs: the cases and the notes of agent_ceb.py (--aux; with --think the notes of think_ceb.py). Output rows: {uid, code, gold, pred,
correct, logp, letter_mass, mode, symbolic_score[, audit]}. Other values of --view and --check-style select variants of what the decision
sees (see their help).
  python code/score_ceb.py --model M --cases cases.jsonl --aux notes.jsonl --out scores.jsonl [--audit --k 8]
"""
import argparse, re, hashlib, math, os, random, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ATTN_IMPL, LETTERS, MULTI_GPU, read_jsonl, resolve_model, write_jsonl, write_manifest
from score_mcq import build_prompt, letter_token_ids
from agent_ceb import RULE, apply_counts, render_check, render_facts, symbolic_score


def log_odds(lp, k):
    o = [lp[j] for j in LETTERS if j != k]; m = max(o); return lp[k] - (m + math.log(sum(math.exp(x - m) for x in o)))


def remove_items(marks, gone):
    """Marks after the evidence items `gone` are taken out of the table: their numbers leave every citation; a mark that rested ONLY on them
    becomes NOT STATED (a mark that keeps other evidence keeps its status - the conservative choice, it makes attributions smaller)."""
    out = {}
    for L in marks:
        out[L] = {}
        for cid, (st, ev) in marks[L].items():
            left = [n for n in ev if n not in gone]
            out[L][cid] = ("NOT STATED", []) if (st != "NOT STATED" and ev and not left) else (st, left)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--aux", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--check-style", default="tallies", choices=["tallies", "marks"], help="marks: show the per-criterion marks only (no 'n of m met' tallies, no reading rule)")
    ap.add_argument("--view", default="full", choices=["full", "check", "account", "redacted"], help="what the decision sees: evidence table + check (full); the criterion check alone (check) - "
                    "a DISCRETE bottleneck: two texts with the same marks get exactly the same decision; notes + the account itself (account) = bottleneck opened, ablation; "
                    "or notes + the account with every sentence that names a diagnosis removed by redact_cases.py (redacted)")
    ap.add_argument("--think", action="store_true", help="pre-fill the decision's native reasoning stored by agent_ceb --think (row 'thinking') before reading the option probabilities")
    ap.add_argument("--audit", action="store_true"); ap.add_argument("--k", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.think and a.audit: print("[score_ceb] --think with --audit: the reported decision pre-fills the native reasoning; the audit (attributions, certificate) is computed on the PLAIN notes-only read-out (the audit does not think)", flush=True)
    name = resolve_model(a.model); cases = read_jsonl(a.cases)[: a.limit or None]; aux = {r["uid"]: r for r in read_jsonl(a.aux)}; cases = [c for c in cases if c["uid"] in aux]
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False); tok.padding_side = "left"
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    dtype = torch.bfloat16; attn = {"attn_implementation": ATTN_IMPL[a.model]} if a.model in ATTN_IMPL else {}
    if a.model in MULTI_GPU and torch.cuda.device_count() > 1: model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto", **attn).eval()
    else: model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **attn).to("cuda").eval()
    lids = letter_token_ids(tok); dev_ = next(model.parameters()).device

    def restyle(check):                                    # --check-style marks: the per-criterion marks with their citations stay, the 'n of m met' tallies
        if a.check_style != "marks": return check             # in the candidate headers and the prescriptive reading rule go, so the decision weighs the marks against the evidence
        check = re.sub(r"(?m)^([A-Z]\. .*?):\s*\d+ of \d+ required criteria met.*$", r"\1:", check)
        return re.sub(r"\n*How to read the check:.*", "", check, flags=re.S).rstrip()

    def read(case, facts, check, thinking=None):           # one unpadded forward pass -> raw log-prob of every option letter, letter mass
        check = restyle(check)
        if a.view == "check": facts = "(not shown - only the criteria check below is available)"
        if a.think and thinking is not None:
            from common import SYSTEM, chat_prompt
            from score_mcq import user_content
            text = chat_prompt(tok, a.model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_content(case, {"facts": facts, "check": check}, "agentB")}], thinking=True, prefill=thinking)
        elif a.view == "redacted":                         # hybrid: notes + the account with every sentence that names a diagnosis removed by script (labels stay blocked)
            from redact_cases import redact                # span deletion, formatting preserved (re-joining the sentences changes the read-out)
            red = dict(case); red["question"] = redact(case["question"])[0]
            text = build_prompt(tok, red, {"facts": facts, "check": check}, "agentS", a.model)
        else: text = build_prompt(tok, case, {"facts": facts, "check": check}, "agentS" if a.view == "account" else "agentB", a.model)
        enc = tok([text], return_tensors="pt", add_special_tokens=False).to(dev_)
        logp = torch.log_softmax(model(**enc).logits[0, -1, :].float(), dim=-1)
        raw = {L: torch.logsumexp(logp[lids[L]], dim=0).item() for L in LETTERS}
        return raw, math.exp(math.log(sum(math.exp(v) for v in raw.values())))

    t0, out = time.time(), []
    part = a.out + ".partial.jsonl"; done_rows = {}              # resume: rows are appended as they are scored; a re-run skips them
    if os.path.exists(part):
        import json as _json
        for line in open(part, encoding="utf-8"):
            try: r_ = _json.loads(line); done_rows[r_["uid"]] = r_
            except ValueError: pass
        print(f"[resume] {len(done_rows)} rows already scored in {os.path.basename(part)}", flush=True)
    part_f = open(part, "a", encoding="utf-8")
    for c in cases:
        if c["uid"] in done_rows: out.append(done_rows[c["uid"]]); continue
        x = aux[c["uid"]]; raw, mass = read(c, x["facts"], x["check"], x.get("thinking")); pred = max(LETTERS, key=lambda L: raw[L])
        row = {"uid": c["uid"], "code": c["code"], "gold": c["gold"], "pred": pred, "correct": int(pred == c["gold"]), "logp": raw, "letter_mass": mass, "mode": "ceb-" + a.view + ("-think" if a.think else ""),
               "symbolic_score": {L: x["symbolic"][L]["score"] for L in LETTERS} if x.get("symbolic") else None, "readout_batch_size": 1}
        if a.audit and x.get("marks") and x["diagnostics"].get("items") is not None:
            if a.think and x.get("thinking"):               # audit baseline without thinking (the counterfactual read-outs below are plain as well)
                raw, _ = read(c, x["facts"], x["check"]); row["pred_plain"] = pred = max(LETTERS, key=lambda L: raw[L]); row["logp_plain"] = raw
            items, marks, crit = x["diagnostics"]["items"], x["marks"], x["criteria"]; base = log_odds(raw, pred); attr = {}
            for cr in crit[pred]:                           # (a) leave one MET criterion of the chosen diagnosis out
                st, ev = marks[pred][cr["id"]]
                if st != "MET": continue
                m2 = remove_items(marks, ev); m2[pred][cr["id"]] = ("NOT STATED", [])
                if x.get("counts"): apply_counts(m2, x["counts"], drop=set(ev)); m2[pred][cr["id"]] = ("NOT STATED", [])   # count criteria follow the surviving symptoms
                sym2 = {L: symbolic_score(m2[L], crit[L]) for L in LETTERS}
                r2, _ = read(c, render_facts(items, drop=set(ev), quotes=x.get("quotes_in_notes", True)), render_check(c, m2, sym2, crit, x.get("counts"), drop=set(ev)) + "\n\n" + RULE)
                attr[cr["id"]] = {"kind": cr["kind"], "items": ev, "drop_in_log_odds": base - log_odds(r2, pred), "answer_changes": max(LETTERS, key=lambda L: r2[L]) != pred,
                                  "logp_after": r2, "score_after": {L: sym2[L]["score"] for L in LETTERS}}   # the read-out and the criterion scores after the removal are kept in the row
            cited = {n for L in LETTERS for (_, e_) in marks[L].values() for n in e_}; cited |= {s_ for it in items if it["n"] in cited for s_ in it.get("sources", [])}
            free = [it["n"] for it in items if it["n"] not in cited and not it.get("sources")]
            rng = random.Random(int(hashlib.sha1(x["facts"].encode()).hexdigest()[:8], 16)); sm = []   # seeded by the NOTES, not by the text id: identical notes get identical smoothing draws
            for _ in range(a.k if free else 0):             # (b) randomised smoothing over the items no criterion cites
                r2, _ = read(c, render_facts(items, drop={n for n in free if rng.random() < 0.5}, quotes=x.get("quotes_in_notes", True)), x["check"]); sm.append(r2)
            smooth = {L: sum(r[L] for r in sm) / len(sm) for L in LETTERS} if sm else dict(raw)
            row["audit"] = {"criterion_attribution": attr, "evidence_dependence": max([v["drop_in_log_odds"] for v in attr.values()] or [0.0]),
                            "n_uncited_items": len(free), "smoothed_logp": smooth, "smoothed_pred": max(LETTERS, key=lambda L: smooth[L]),
                            "stability": (sum(max(LETTERS, key=lambda L: r[L]) == pred for r in sm) / len(sm)) if sm else 1.0, "n_forward_passes": 1 + len(attr) + len(sm)}
        out.append(row); import json as _json; part_f.write(_json.dumps(row, ensure_ascii=False) + "\n"); part_f.flush()
    part_f.close(); out.sort(key=lambda r: r["uid"]); write_jsonl(a.out, out); os.remove(part)
    write_manifest(os.path.dirname(a.out), "score_ceb:" + os.path.basename(a.out), vars(a), model=name, extra={"dtype": str(dtype), "attn": attn.get("attn_implementation", "default"), "gpu": torch.cuda.get_device_name(0)})
    n = len(out); print(f"model={a.model} mode=ceb n={n} accuracy={sum(r['correct'] for r in out)/n:.4f} mean_letter_mass={sum(r['letter_mass'] for r in out)/n:.4f}"
                        + (f" mean_dependence={sum(r['audit']['evidence_dependence'] for r in out if 'audit' in r)/max(1, sum('audit' in r for r in out)):.3f} mean_stability={sum(r['audit']['stability'] for r in out if 'audit' in r)/max(1, sum('audit' in r for r in out)):.3f}" if a.audit else "")
                        + f" seconds={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
