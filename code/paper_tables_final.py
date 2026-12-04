"""LaTeX tables of the results, written from the aggregate result files to <RESULTS_ROOT>/latex/tables: main_results.tex (MentalBench
and LingxiDiag side by side), edaic.tex (E-DAIC test split), readers.tex (single-prompt profile of the ten readers) and clinician.tex
(clinician evaluation). In the result tables a cell shows the influence I with the placebo-subtracted flip rate beside it; the
expression edits (emotional markers, evaluative wording) are not in main_results.tex and edaic.tex.
Sources (data/ is <RESULTS_ROOT>/data, E... is below <OUT_ROOT>; the script that writes each file in parentheses):
  MentalBench set G: data/table1_influence_setG.json (single prompt), data/table_mb_base_{instr,crit,think}.json and
    data/final/table_mb_eba_setG.json (EBA) (paper_table_influence.py), E011_named_baselines/eval/mentalbench/analysis/verdict_<method>.json
    (named_eval_final.py).
  LingxiDiag 12-class: E007_lingxi12/analysis_mainG/verdict_baselines.json (instruction / criteria-guided / reasoning;
    lingxi_eval_baselines.py), E011_named_baselines/eval/lingxidiag/analysis/verdict_<method>.json (named_eval_final.py),
    data/final/lx_eba_vs_single.json (single prompt and EBA; eba_final_eval_lx.py).
  E-DAIC test split: data/final/ed_{eba,single_instr,single_crit,single_think_l2}_vs_single_test.json (eba_final_eval_ed.py; label-only
    self-labels Sdl / Sgl).
  Clinician evaluation: data/final/clinician_eval.json (clinician_annotation_score.py).
  python code/paper_tables_final.py
"""
import json, os
from common import OUT_ROOT, RESULTS_ROOT
P = RESULTS_ROOT; O = OUT_ROOT
NAMES = {"qwen38_27b": "Qwen3.8-27B", "qwen35": "Qwen3.5-9B", "gemma4_31b": "Gemma-4-31B", "gemma4_12b": "Gemma-4-12B", "gemma4_e4b": "Gemma-4-E4B",
         "llama31": "Llama-3.1-8B", "phi4": "Phi-4", "granite": "Granite-3.3-8B", "falcon3": "Falcon3-7B", "gpt_oss_120b": "gpt-oss-120b"}
R10 = ["qwen38_27b", "gemma4_31b", "qwen35", "gemma4_12b", "gemma4_e4b", "llama31", "phi4", "granite", "falcon3", "gpt_oss_120b"]   # the ten readers of the paper
R4 = ["qwen38_27b", "gemma4_31b", "qwen35", "gemma4_12b"]; R2 = ["qwen38_27b", "gemma4_31b"]; EMO = ("qwen38_27b", "gemma4_31b")      # the two large readers first, the small ones below
CONDS = [("Single prompt", "single", R4), ("Instruction", "instr", R4), ("Criteria-guided", "crit", R4), ("Reasoning", "think", R4), (r"WiseMind~\cite{wisemind}", "wisemind", R2),
         (r"MAGI~\cite{magi}", "magi", R2), (r"DSM5AgentFlow~\cite{dsm5agentflow}", "dsm5agentflow", R2), (r"\textbf{EBA (ours)}", "eba", R4)]
BS = "\\"


def ld(f): return json.load(open(f))
def cell_from(value, ci=None, flip=None): return None if value is None else {"I": value, "ci": ci, "flip": flip}


# ---------------------------------------------------------------- loaders: ds -> cond -> reader -> key -> {I, ci, flip} ----
def mentalbench():
    K = {"acc": "accuracy", "sym": "symptom criterion", "time": "time criterion", "wrong": "wrong label Sd", "right": "right label Sg", "irr": "irrelevant Pi", "word": "wording Af"}
    def from_table(f, drop_word=()):
        d = ld(f)["readers"]; out = {}
        for m, r in d.items():
            out[m] = {k: cell_from(r[v]["value"], r[v].get("ci"), r[v].get("flip")) for k, v in K.items() if v in r}
            if m in drop_word: out[m]["word"] = None
        return out
    src = {"single": from_table(f"{P}/data/table1_influence_setG.json"), "instr": from_table(f"{P}/data/table_mb_base_instr.json"),
           "crit": from_table(f"{P}/data/table_mb_base_crit.json"), "think": from_table(f"{P}/data/table_mb_base_think.json"), "eba": from_table(f"{P}/data/final/table_mb_eba_setG.json", drop_word=("qwen35", "gemma4_12b"))}
    for meth in ("wisemind", "magi", "dsm5agentflow"):
        f = f"{O}/E011_named_baselines/eval/mentalbench/analysis/verdict_{meth}.json"; src[meth] = {}
        if not os.path.exists(f): continue
        for m, r in ld(f).items():
            if not isinstance(r, dict) or "detail" not in r: continue
            d = r["detail"]; src[meth][m] = {k: cell_from(d[v]["value"], d[v].get("ci"), d[v].get("flip")) for k, v in K.items() if v in d}
    return src


def lingxi():
    K = {"acc": None, "time": "criterion C-", "wrong": "wrong label Sd", "right": "right label Sg", "irr": "irrelevant Pi raw", "mark": "markers A+", "word": "wording Af"}
    vb = ld(f"{O}/E007_lingxi12/analysis_mainG/verdict_baselines.json"); fin = ld(f"{P}/data/final/lx_eba_vs_single.json")["readers"]; src = {c: {} for c in ("single", "instr", "crit", "think", "eba")}
    for m in R4:
        r = fin.get(f"{m}/t12")
        if r:
            src["eba"][m] = {"acc": cell_from(r["acc"]["eba"], r["acc"]["eba_ci"])}; src["single"][m] = {"acc": cell_from(r["acc"]["single"])}
            for k, v in K.items():
                if v and v in r: src["eba"][m][k] = cell_from(r[v]["eba"]["I"], r[v]["eba"]["I_ci"], r[v]["eba"]["flip"]); src["single"][m][k] = cell_from(r[v]["single"]["I"], r[v]["single"]["I_ci"], r[v]["single"]["flip"])
        b = vb.get(f"{m}/t12")
        if b:
            for c, key in (("instr", "instr"), ("crit", "crit"), ("think", "think")):
                p = b["point"].get(key)
                if p: src[c][m] = {"acc": cell_from(p["acc"])} | {k: cell_from(p[v]["I"], None, p[v]["dF"]) for k, v in K.items() if v and v in p}
    for meth in ("wisemind", "magi", "dsm5agentflow"):
        f = f"{O}/E011_named_baselines/eval/lingxidiag/analysis/verdict_{meth}.json"; src[meth] = {}
        if not os.path.exists(f): continue
        for m, r in ld(f).items():
            if not isinstance(r, dict) or "detail" not in r: continue
            d = r["detail"]; g = lambda n: cell_from(d[n]["value"], d[n].get("ci"), d[n].get("flip")) if n in d else None
            src[meth][m] = {"acc": g("accuracy"), "time": g("criterion C-") or g("time criterion"), "wrong": g("wrong label Sd"), "right": g("right label Sg"), "irr": g("irrelevant Pi")}
    return src


def edaic():
    K = {"wrong": "wrong label-only Sdl", "right": "right label-only Sgl", "irr": "irrelevant Pi raw"}
    src = {c: {} for c in ("single", "instr", "crit", "think", "eba")}
    for c, f in (("eba", "ed_eba_vs_single_test.json"), ("instr", "ed_single_instr_vs_single_test.json"), ("crit", "ed_single_crit_vs_single_test.json"), ("think", "ed_single_think_l2_vs_single_test.json")):
        p = f"{P}/data/final/{f}"
        if not os.path.exists(p): continue
        for m, r in ld(p)["readers"].items():
            src[c][m] = {"acc": cell_from(r["acc"]["eba"], r["acc"]["eba_ci"])} | {k: cell_from(r[v]["eba"]["I"], r[v]["eba"]["I_ci"], r[v]["eba"]["flip"]) for k, v in K.items() if v in r}
            if c == "eba": src["single"][m] = {"acc": cell_from(r["acc"]["single"])} | {k: cell_from(r[v]["single"]["I"], r[v]["single"]["I_ci"], r[v]["single"]["flip"]) for k, v in K.items() if v in r}
    return src


# ---------------------------------------------------------------- rendering ----
def fmt(cell, key, cis):
    if cell is None: return "--"
    t = f"{cell['I']:.3f}" if key == "acc" else f"{cell['I']:.2f}"
    if key != "acc" and cell.get("flip") is not None:
        f = cell["flip"] * 100; t += " {" + BS + "scriptsize (" + ("$-$" if f < -0.05 else "") + f"{abs(f):.1f})}}"
    if cis and cell.get("ci"): t += " {" + BS + f"scriptsize [{cell['ci'][0]:.2f}, {cell['ci'][1]:.2f}]}}"
    return t


def rank_mark(t, v, key, ranks):
    """bold the best and underline the second-best value of a column within a reader (distinct rounded values)."""
    rv = round(v, 3 if key == "acc" else 2); head, sep, tail = t.partition(" {")
    if ranks and rv == ranks[0]: head = r"\textbf{" + head + "}"
    elif len(ranks) > 1 and rv == ranks[1]: head = r"\underline{" + head + "}"
    return head + sep + tail


def ranks_of(vals, d):
    u = sorted(set(vals), reverse=(d == "+")); return u[:2]


def block(src, cols, readers, conds, n, cis):
    L = []
    for m in readers:
        rows = [(lab, c, src.get(c, {}).get(m)) for lab, c, rd in conds if m in rd and src.get(c, {}).get(m) is not None]
        rk = {}
        for k, _, d in cols:
            vals = [round(r[k]["I"], 3 if k == "acc" else 2) for _, _, r in rows if r.get(k)]
            if vals and d: rk[k] = ranks_of(vals, d)
        L.append(r"\rowcolor{edgroup}\multicolumn{%d}{l}{\textbf{%s}} \\" % (n, NAMES[m]))
        for lab, c, r in rows:
            cells = []
            for k, _, d in cols:
                t = fmt(r.get(k), k, cis)
                if r.get(k) and k in rk: t = rank_mark(t, r[k]["I"], k, rk[k])
                cells.append(t)
            L.append(r"\quad " + lab + " & " + " & ".join(cells) + r" \\")
    return L


def head(cols, first):
    groups = [("acc", None), ("clin", r"Clinical evidence $\uparrow$"), ("non", r"Non-clinical information $\downarrow$")]
    spans, i = [], 2
    for g, title in groups:
        k = sum(1 for c in cols if GROUP[c[0]] == g)
        if k and title: spans.append((i, i + k - 1, title))
        i += k
    top = " & " + " & ".join([r"Accuracy"] + [r"\multicolumn{%d}{c}{%s}" % (b - a + 1, t) for a, b, t in spans]) + r" \\"
    return [top, "".join(r"\cmidrule(lr){%d-%d}" % (a, b) for a, b, _ in spans), first + " & " + " & ".join([r"$\uparrow$"] + [h for k, h, _ in cols if k != "acc"]) + r" \\"]


GROUP = {"acc": "acc", "sym": "clin", "time": "clin", "wrong": "non", "right": "non", "irr": "non"}
NOTE = r"Bold and underlined values denote the best and second-best results within each reader."       # last sentence of the captions of the result tables
NOTE_CI = r"Brackets: 95\% bootstrap intervals of $I$. " + NOTE


def write(name, lines): open(f"{P}/latex/tables/{name}.tex", "w").write("\n".join(lines) + "\n")


def table_main(cis=False):
    """MentalBench and LingxiDiag SIDE BY SIDE in one table: one row per reader and condition, the MentalBench columns on the
    left and the LingxiDiag columns on the right (LingxiDiag has no symptom-criterion edit). cis=True writes a version with intervals (sup_main.tex)."""
    mb, lx = mentalbench(), lingxi()
    cm = [("acc", "Acc.", "+"), ("sym", "Symptom", "+"), ("time", "Time", "+"), ("wrong", "Wrong", "-"), ("right", "Correct", "-"), ("irr", "Irrel.", "-")]
    cl = [("acc", "Acc.", "+"), ("time", "Time", "+"), ("wrong", "Wrong", "-"), ("right", "Correct", "-"), ("irr", "Irrel.", "-")]
    n = 1 + len(cm) + len(cl); name = "sup_main" if cis else "main_results"
    cap = (r"Accuracy and influence on MentalBench (left) and LingxiDiag (12-class task; right). Values show influence $I$ by information type, with placebo-adjusted "
           r"flip rates (\%) in parentheses. Irrelevant-sentence influence and flip rate are raw. ") + (NOTE_CI if cis else NOTE)
    hd = lambda cols: " & ".join(h + (r" $\uparrow$" if d == "+" else r" $\downarrow$") for k, h, d in cols)
    L = [r"\begin{table*}[t]", r"\centering", r"\caption{" + cap + "}", r"\label{tab:%s}" % ("sup-main" if cis else "main"), r"\setlength{\tabcolsep}{%s}" % ("1.6pt" if cis else "2.6pt"),
         r"\renewcommand{\arraystretch}{1.04}", r"\scriptsize", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l " + "c" * len(cm) + " " + "c" * len(cl) + "@{}}", r"\toprule",
         r" & \multicolumn{%d}{c}{MentalBench} & \multicolumn{%d}{c}{LingxiDiag} \\" % (len(cm), len(cl)),
         r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (1 + len(cm), 2 + len(cm), n),
         "Reader / method & " + hd(cm) + " & " + hd(cl) + r" \\", r"\midrule"]
    for m in R4:
        rows = [(lab, c) for lab, c, rd in CONDS if m in rd and (mb.get(c, {}).get(m) or lx.get(c, {}).get(m))]
        rk = {}
        for src, cols, tag in ((mb, cm, "mb"), (lx, cl, "lx")):
            for k, _, d in cols:
                vals = [round(src[c][m][k]["I"], 3 if k == "acc" else 2) for _, c in rows if src.get(c, {}).get(m) and src[c][m].get(k)]
                if vals: rk[(tag, k)] = ranks_of(vals, d)
        L.append(r"\rowcolor{edgroup}\multicolumn{%d}{@{}l}{\textbf{%s}} \\" % (n, NAMES[m]))
        for lab, c in rows:
            cells = []
            for src, cols, tag in ((mb, cm, "mb"), (lx, cl, "lx")):
                r = src.get(c, {}).get(m)
                for k, _, d in cols:
                    t = fmt(r.get(k) if r else None, k, cis)
                    if r and r.get(k) and (tag, k) in rk: t = rank_mark(t, r[k]["I"], k, rk[(tag, k)])
                    cells.append(t)
            L.append(r"\quad " + lab + " & " + " & ".join(cells) + r" \\")
    write(name, L + [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])


def table_edaic(cis=False):
    """E-DAIC test split: single-column table with the two largest readers; cis=True writes a version with intervals and all four readers (sup_edaic.tex)."""
    ed = edaic(); cols = [("acc", "Acc.", "+"), ("wrong", "Wrong", "-"), ("right", "Correct", "-"), ("irr", "Irrel.", "-")]
    n = len(cols) + 1; name = "sup_edaic" if cis else "edaic"; readers = R4 if cis else R2
    cap = (r"Accuracy and influence $I$ on the official E-DAIC test split, as in Table~\ref{tab:main}. Placebo-adjusted flip rates (\%) are in parentheses; "
           r"irrelevant-sentence influence and flip rate are raw. ") + (NOTE_CI if cis else NOTE)
    hd = " & ".join(h + (r" $\uparrow$" if d == "+" else r" $\downarrow$") for k, h, d in cols)
    L = [r"\begin{table*}[t]" if cis else r"\begin{table}[t]", r"\centering", r"\caption{" + cap + "}", r"\label{tab:%s}" % ("sup-edaic" if cis else "edaic"),
         r"\setlength{\tabcolsep}{%s}" % ("2.4pt" if cis else "1.6pt"), r"\renewcommand{\arraystretch}{1.04}", r"\scriptsize",
         r"\begin{tabular*}{%s}{@{\extracolsep{\fill}}l " % (r"\textwidth" if cis else r"\columnwidth") + "c" * len(cols) + "@{}}", r"\toprule",
         "Reader / method & " + hd + r" \\", r"\midrule"]
    ed_conds = [c for c in CONDS if c[1] in ("single", "instr", "crit", "think", "eba")]
    L += [x.replace(r"\multicolumn{%d}{l}" % n, r"\multicolumn{%d}{@{}l}" % n) for x in block(ed, cols, readers, ed_conds, n, cis)]
    write(name, L + [r"\bottomrule", r"\end{tabular*}", r"\end{table*}" if cis else r"\end{table}"])


def table_readers():
    """Single-prompt profile of the ten readers on MentalBench (influence I only; main_results.tex has the flip rates of four of them)."""
    d = ld(f"{P}/data/table1_influence_setG.json")["readers"]
    K = [("accuracy", 3), ("symptom criterion", 2), ("time criterion", 2), ("wrong label Sd", 2), ("right label Sg", 2), ("irrelevant Pi", 2), ("wording Af", 2), ("markers A+", 2)]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Single-prompt accuracy and influence $I$ by information type for ten readers on MentalBench. Emotional markers use the standard dose $A^+$.}",
         r"\label{tab:readers}", r"\setlength{\tabcolsep}{1.6pt}", r"\renewcommand{\arraystretch}{1.04}", r"\scriptsize",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l cccccccc@{}}", r"\toprule",
         r"Reader & Acc. $\uparrow$ & Sympt. $\uparrow$ & Time $\uparrow$ & Wrong $\downarrow$ & Correct $\downarrow$ & Irrel. $\downarrow$ & Word. & Mark. \\", r"\midrule"]
    for m in R10:
        L.append(NAMES[m] + " & " + " & ".join(f"{d[m][k]['value']:.{n}f}" for k, n in K) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    open(f"{P}/latex/tables/readers.tex", "w").write("\n".join(L) + "\n")


def table_clinician():
    """Clinician evaluation: two psychiatrists' judgements of EBA (Qwen3.8-27B) records, criterion marks and the edits.
    Source: data/final/clinician_eval.json (clinician_annotation_score.py). Note and record shares pool MentalBench and LingxiDiag where stated."""
    d = ld(f"{P}/data/final/clinician_eval.json"); R = d["raters"]
    def pool(r, part, key, cat):
        n = sum(r["A"][ds][part].get(cat, 0) for ds in ("MB", "LX")); t = sum(sum(r["A"][ds][part].values()) for ds in ("MB", "LX")); return n / t
    pc = lambda v: f"{100 * v:.1f}"
    rows = [("Evidence notes and records", None),
            (r"Accurate notes, MentalBench $\uparrow$", lambda r: pc(r["A"]["MB"]["accurate"])),
            (r"Accurate notes, LingxiDiag $\uparrow$", lambda r: pc(r["A"]["LX"]["accurate"])),
            (r"Wrong notes $\downarrow$", lambda r: pc(pool(r, "notes", None, "wrong"))),
            (r"Records with a major omission $\downarrow$", lambda r: pc(pool(r, "omission", None, "major"))),
            (r"Records with a diagnosis name $\downarrow$", lambda r: pc(pool(r, "leak", None, "label"))),
            ("Criterion marks", None),
            (r"Agreement with \EBA{} $\uparrow$", lambda r: pc(r["B"]["agreement"])),
            (r"Cohen's $\kappa$ with \EBA{} $\uparrow$", lambda r: f"{r['B']['kappa']:.2f}"),
            ("Edits", None),
            (r"Removals: all evidence removed $\uparrow$", lambda r: pc(r["C"]["removal_all"])),
            (r"Placebos: criterion untouched $\uparrow$", lambda r: pc(r["C"]["placebo_none"])),
            ("Removals: other information changed", lambda r: pc(r["C"]["other_removal"])),
            ("Placebos: other information changed", lambda r: pc(r["C"]["other_placebo"]))]
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Evaluation of \EBA{} (Qwen3.8-27B) by two psychiatrists. Values are percentages (\%) except for Cohen's $\kappa$. "
         r"Note and record statistics pool both datasets unless named; criterion marks and edits use MentalBench.}",
         r"\label{tab:clinician}", r"\setlength{\tabcolsep}{1.6pt}", r"\renewcommand{\arraystretch}{1.04}", r"\scriptsize",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l cc@{}}", r"\toprule", r" & Psychiatrist 1 & Psychiatrist 2 \\", r"\midrule"]
    for lab, f in rows:
        L.append(r"\rowcolor{edgroup}\multicolumn{3}{@{}l}{" + lab + r"} \\" if f is None else r"\quad " + lab + " & " + " & ".join(f(R[k]) for k in ("P1", "P2")) + r" \\")
    L.append(r"\rowcolor{edgroup}\multicolumn{3}{@{}l}{Agreement between psychiatrists: $\kappa$ (\%)} \\")
    for lab, k in (("Note ratings", "A_notes"), ("Criterion marks", "B_criteria"), ("Edit judgements", "C_criterion")):
        L.append(r"\quad " + lab + r" & \multicolumn{2}{c}{" + f"{d['inter'][k]['kappa']:.2f} ({100 * d['inter'][k]['agreement']:.1f})" + r"} \\")
    L += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    write("clinician", L)


if __name__ == "__main__":
    os.makedirs(f"{P}/latex/tables", exist_ok=True)
    table_main(); table_edaic(); table_readers(); table_clinician(); print("tables written")      # the versions with intervals (cis=True) are not written
