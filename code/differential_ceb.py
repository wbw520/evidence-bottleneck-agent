"""Differential rule of the Evidence-Bottleneck Agent (EBA; named ceb in file and option names): when the two best candidates of the agent's
decision are the same disorder in different presentations / specifiers, the per-candidate checklist cannot separate them. This step asks the
model ONE targeted question that DSM-5 uses to separate exactly that pair, answered from the agent's own numbered evidence items (citations
required and checked by the script), and the SCRIPT applies the DSM-5 rule. The result is added to the notes as a DIFFERENTIAL section
(before the reading rule, so it survives the marks view) and stored in the row as 'differential'; override_diff.py turns a conclusion into
the decision. Accounts outside the groups are untouched.
  ADHD group (D001 combined / D002 inattentive / D003 hyperactive-impulsive): the distinct inattention (A1) and hyperactivity-impulsivity (A2)
    symptoms are listed separately with item numbers; >= 5 in both -> combined; >= 5 in one and <= 2 in the other -> that presentation; else
    undecided.
  Psychosis-mood group (D006, D007, D008, D010, D013, D015): psychotic symptoms stated? psychotic symptoms for >= 2 weeks WITHOUT a mood episode?
    a manic episode? -> no psychosis: MDD (D013) / bipolar I (D008); psychosis only within mood episodes: MDD with psychotic features (D015) /
    bipolar I with psychotic features (D010); psychosis >= 2 weeks without mood episode: schizoaffective, bipolar type (D006) / depressive (D007).
  Every answer the rule uses must be explicit (YES / NO). A conclusion is used only if the concluded diagnosis is one of the two best
  candidates; otherwise the account is 'undecided'. (--rules v1 is a looser variant, see its help.)
One model call per unique prompt (identical notes -> identical answer).
Inputs: the cases, the notes (agent_ceb.py), the decision scores whose two best options trigger the step (score_ceb.py) and a cases file
that maps every diagnosis name to its disorder code. Output: the notes with the DIFFERENTIAL section and the 'differential' field.
  python code/differential_ceb.py --model M --cases cases.jsonl --notes notes.jsonl --decision scores.jsonl --names-from cases_O.jsonl --out notes_diff.jsonl
"""
import argparse, collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MULTI_GPU, chat_prompt, read_jsonl, resolve_model, write_jsonl, write_manifest

ADHD = {"D001", "D002", "D003"}; PSY = {"D006", "D007", "D008", "D010", "D013", "D015"}      # schizophrenia (D005) is not in the group: no rule concludes it
Q_ADHD = ("Below are numbered evidence items extracted from a patient's account. Using ONLY these items, list the distinct symptoms of each ADHD "
          "domain that the items state.\nINATTENTION symptoms (DSM-5 A1): careless mistakes / missing details; trouble sustaining attention; seems not "
          "to listen; fails to follow through or finish tasks; trouble organising; avoids tasks needing sustained mental effort; loses things; easily "
          "distracted; forgetful in daily activities.\nHYPERACTIVITY-IMPULSIVITY symptoms (DSM-5 A2): fidgets / squirms; leaves seat when expected to "
          "stay; runs about or feels restless; unable to do leisure activities quietly; 'on the go' / driven by a motor; talks excessively; blurts out "
          "answers; trouble waiting their turn; interrupts or intrudes on others.\nOne line per distinct symptom, exactly in this format:\n"
          "INATTENTION | <which A1 symptom> | [item numbers]\nHYPERACTIVITY | <which A2 symptom> | [item numbers]\nCount each DSM symptom at most once. "
          "Output only these lines (or NONE).\n\nEvidence items:\n{facts}")
Q_PSY = ("Below are numbered evidence items extracted from a patient's account. Using ONLY these items, answer three questions. Answer each with "
         "YES [item numbers], NO [item numbers] or NOT STATED.\n1. PSYCHOSIS: do the items state delusions or hallucinations?\n2. PSYCHOSIS_WITHOUT_MOOD: "
         "do the items state that delusions or hallucinations were present for two weeks or more at a time when the mood was NOT disturbed (no "
         "depressive and no manic episode at that time)?\n3. MANIA: do the items state a period of abnormally elevated, expansive or irritable mood with "
         "increased energy (a manic episode)?\nAnswer in exactly three lines:\nPSYCHOSIS: ...\nPSYCHOSIS_WITHOUT_MOOD: ...\nMANIA: ...\n\nEvidence items:\n{facts}")
NAME = {"D001": "ADHD, combined presentation", "D002": "ADHD, predominantly inattentive presentation", "D003": "ADHD, predominantly hyperactive/impulsive presentation",
        "D006": "schizoaffective disorder, bipolar type", "D007": "schizoaffective disorder, depressive type", "D008": "bipolar I disorder",
        "D010": "bipolar I disorder with psychotic features", "D013": "major depressive disorder", "D015": "major depressive disorder with psychotic features"}


def items_of(r): return {x["n"] for x in r["diagnostics"].get("items", [])}


def parse_adhd(out, valid):
    dom = {"INATTENTION": set(), "HYPERACTIVITY": set()}; cites = {"INATTENTION": set(), "HYPERACTIVITY": set()}
    for line in out.splitlines():
        m = re.match(r"\s*[-*]?\s*\**(INATTENTION|HYPERACTIVITY)\**\s*\|\s*(.+?)\s*\|\s*\[([^\]]*)\]", line.strip(), re.I)
        if not m: continue
        ns = {int(x) for x in re.findall(r"\d+", m.group(3))} & valid
        if ns: d = m.group(1).upper(); dom[d].add(m.group(2).lower().strip()[:40]); cites[d] |= ns
    return len(dom["INATTENTION"]), len(dom["HYPERACTIVITY"]), cites


def parse_psy(out, valid):
    ans = {}
    for key in ("PSYCHOSIS_WITHOUT_MOOD", "PSYCHOSIS", "MANIA"):
        m = re.search(rf"(?m)^\s*(?:\d+[.)]\s*)?\**{key}\**\s*:\s*\**\s*(NOT STATED|YES|NO)\b\**\s*(\[[^\]]*\])?", out, re.I)
        if m and key not in ans:
            v = m.group(1).upper(); ns = {int(x) for x in re.findall(r"\d+", m.group(2) or "")} & valid
            ans[key] = (v if (v != "YES" or ns) else "NOT STATED", sorted(ns))
    return ans


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--notes", required=True)
    ap.add_argument("--decision", required=True, help="the agent's decision scores (logp per option) whose two best candidates trigger the step")
    ap.add_argument("--names-from", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", default="", help="notes_diff file of an earlier run: its stored raw answers are re-used (no model call) and only the rules are re-applied")
    ap.add_argument("--rules", default="v2", choices=["v1", "v2"], help="v2 (default): decide only on EXPLICIT answers and only between the two best candidates; ADHD: >=5 in one domain and <=2 in the other. v1: a mania / psychosis-without-mood answer that is NOT STATED counts as NO, any option of the case may be concluded; ADHD: >=5 in one domain"); a = ap.parse_args()
    if not a.reuse: from vllm import LLM, SamplingParams
    cases = {c["uid"]: c for c in read_jsonl(a.cases)}; notes = read_jsonl(a.notes); dec = {r["uid"]: r for r in read_jsonl(a.decision)}
    code_of = {c["options"][c["gold"]]: c["code"] for c in read_jsonl(a.names_from)}
    todo = []                                              # (index in notes, group)
    for i, r in enumerate(notes):
        c = cases.get(r["uid"]); d = dec.get(r["uid"])
        if not c or not d: continue
        top = sorted(d["logp"], key=d["logp"].get, reverse=True)[:2]; codes = {code_of.get(c["options"][L]) for L in top}
        g = "adhd" if codes <= ADHD else "psy" if codes <= PSY else None
        if g: todo.append((i, g))
    if a.reuse:                                            # offline: the question depends only on the group and the facts -> reuse the stored answer
        old = {r["uid"]: r.get("differential") for r in read_jsonl(a.reuse)}
        prompts = [f"{g}\x1f{notes[i]['facts']}" for i, g in todo]; ans = {}
        for (i, g), p_ in zip(todo, prompts):
            d = old.get(notes[i]["uid"])
            if d and d.get("group") == g: ans.setdefault(p_, d["raw"])
        keep = [(t, p_) for t, p_ in zip(todo, prompts) if p_ in ans]; todo, prompts = [t for t, _ in keep], [p_ for _, p_ in keep]; uniq = list(ans)
    else:
        kw = {"limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0}} if a.model in MULTI_GPU or a.model.startswith(("gemma4", "qwen35")) else {}
        llm = LLM(resolve_model(a.model), dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=0.90, seed=20260918, max_num_seqs=128, **kw); tok = llm.get_tokenizer()
        prompts = [chat_prompt(tok, a.model, [{"role": "user", "content": (Q_ADHD if g == "adhd" else Q_PSY).format(facts=notes[i]["facts"])}]) for i, g in todo]
        uniq = list(dict.fromkeys(prompts)); gen = llm.generate(uniq, SamplingParams(temperature=0.0, max_tokens=700)); ans = {p: o.outputs[0].text for p, o in zip(uniq, gen)}
    stat = collections.Counter(); out = [dict(r) for r in notes]
    for (i, g), p in zip(todo, prompts):
        r = out[i]; c = cases[r["uid"]]; opts = {code_of.get(v): k for k, v in c["options"].items()}; valid = items_of(r); raw = ans[p]; concl = None
        if g == "adhd":
            ni, nh, cites = parse_adhd(raw, valid)
            if a.rules == "v1": concl = "D001" if ni >= 5 and nh >= 5 else "D002" if ni >= 5 else "D003" if nh >= 5 else None
            else: concl = "D001" if ni >= 5 and nh >= 5 else "D002" if ni >= 5 and nh <= 2 else "D003" if nh >= 5 and ni <= 2 else None
            text = f"inattention symptoms {ni} [{', '.join(map(str, sorted(cites['INATTENTION'])))}], hyperactivity-impulsivity symptoms {nh} [{', '.join(map(str, sorted(cites['HYPERACTIVITY'])))}] (DSM-5: 5 or more in a domain)"
        else:
            q = parse_psy(raw, valid); ps, pw, mn = (q.get(k, ("NOT STATED", []))[0] for k in ("PSYCHOSIS", "PSYCHOSIS_WITHOUT_MOOD", "MANIA"))
            if a.rules == "v1":
                if ps == "NO": concl = "D008" if mn == "YES" else "D013"
                elif ps == "YES": concl = ("D006" if mn == "YES" else "D007") if pw == "YES" else ("D010" if mn == "YES" else "D015")
            elif mn in ("YES", "NO"):                      # v2: every answer the rule uses must be explicit (YES / NO); NOT STATED -> undecided
                if ps == "NO": concl = "D008" if mn == "YES" else "D013"
                elif ps == "YES" and pw in ("YES", "NO"): concl = ("D006" if mn == "YES" else "D007") if pw == "YES" else ("D010" if mn == "YES" else "D015")
            text = "; ".join(f"{k.lower().replace('_', ' ')}: {q.get(k, ('NOT STATED', []))[0]}" + (f" {q[k][1]}" if k in q and q[k][1] else "") for k in ("PSYCHOSIS", "PSYCHOSIS_WITHOUT_MOOD", "MANIA"))
        top2 = {code_of.get(c["options"][L]) for L in sorted(dec[r["uid"]]["logp"], key=dec[r["uid"]]["logp"].get, reverse=True)[:2]}
        used = concl if concl in opts and (a.rules == "v1" or concl in top2) else None; stat[(g, "decided" if used else "undecided")] += 1   # v2: only between the two best candidates
        sec = f"DIFFERENTIAL ({'ADHD presentation' if g == 'adhd' else 'psychosis and mood'}): {text}." + (f" By the DSM-5 rule this supports {opts[used]}. {c['options'][opts[used]]}." if used else " The DSM-5 rule does not decide between the candidates from the stated evidence.")
        chk = r["check"]; k = chk.find("How to read the check:")
        r["check"] = (chk[:k].rstrip() + "\n\n" + sec + "\n\n" + chk[k:]) if k >= 0 else chk.rstrip() + "\n\n" + sec
        r["differential"] = {"group": g, "raw": raw, "conclusion": concl, "used": opts.get(used) if used else None}
    write_jsonl(a.out, out); write_manifest(os.path.dirname(a.out), "differential_ceb:" + os.path.basename(a.out), vars(a), model=resolve_model(a.model) if not a.reuse else a.model, extra={"q_adhd": Q_ADHD, "q_psy": Q_PSY})
    print(f"differential model={a.model} triggered={len(todo)} unique_prompts={len(uniq)} " + " ".join(f"{g}_{s}={n}" for (g, s), n in sorted(stat.items())), flush=True)


if __name__ == "__main__":
    main()
