"""LaTeX tables written from the aggregate result files to <RESULTS_ROOT>/latex/tables, so that no number is copied by hand:
edits.tex (the counterfactual edits with examples, affect change and case counts) and gpt.tex (GPT-6.1 Sol: single prompt and EBA notes).
Sources in <RESULTS_ROOT>/data: manipulation_checks.json (paper_manipulation_checks.py), table1_influence_set{G,Q}.json
(paper_table_influence.py), affect_dose_setG.json (paper_affect_dose.py), final/gpt61sol_mb.json (api_eval.py).
The other tables are written by paper_tables_final.py.
  python code/paper_make_tables.py
"""
import json, os
from common import RESULTS_ROOT
P = RESULTS_ROOT


def write(name, lines): open(f"{P}/latex/tables/{name}.tex", "w").write("\n".join(lines) + "\n")


def table_gpt():
    """GPT-6.1 Sol: single-column table with the metrics in the columns, named as in the main results table. The API returns letters
    only, so the cells are accuracy and placebo-subtracted flip rates (%); rows: single prompt, EBA notes (EBA; named ceb in file and
    option names), paired difference."""
    d = json.load(open(f"{P}/data/final/gpt61sol_mb.json")); C = d["conditions"]; D = d["ceb_minus_single"]; S, E = C["GPT-6.1 Sol single"], C["GPT-6.1 Sol ceb"]
    cols = [("accuracy", "Acc.\\ $\\uparrow$"), ("symptom criterion", "Symptom $\\uparrow$"), ("time criterion", "Time $\\uparrow$"), ("wrong label Sd", "Wrong $\\downarrow$"),
            ("right label Sg", "Correct $\\downarrow$"), ("irrelevant Pi", "Irrel.\\ $\\downarrow$")]
    v = lambda r, k: f"{r[k][0]:.3f}" if k == "accuracy" else ("" if r[k][0] >= 0 else "$-$") + f"{abs(r[k][0]) * 100:.1f}"
    dv = lambda k: ("+" if D[k][0] >= 0 else "$-$") + (f"{abs(D[k][0]):.3f}" if k == "accuracy" else f"{abs(D[k][0]) * 100:.1f}")
    ci = lambda k: "[" + ",".join(("" if x >= 0 else "$-$") + (f"{abs(x):.3f}" if k == "accuracy" else f"{abs(x) * 100:.1f}") for x in D[k][1]) + "]"
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{GPT-6.1 Sol on %s MentalBench accounts. Accuracy and placebo-adjusted flip rates (\%%) for the single prompt and \EBA{} notes; "
         r"the irrelevant-sentence rate is raw. $\Delta$ is notes minus single prompt, with flip-rate differences in percentage points.}" % f"{d['n']:,}",
         r"\label{tab:gpt}", r"\setlength{\tabcolsep}{3pt}", r"\scriptsize", r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l" + "c" * len(cols) + "@{}}", r"\toprule",
         "Condition & " + " & ".join(h for _, h in cols) + r" \\", r"\midrule",
         "Single prompt & " + " & ".join(v(S, k) for k, _ in cols) + r" \\",
         r"\EBA{} notes & " + " & ".join(v(E, k) for k, _ in cols) + r" \\", r"\midrule",
         r"$\Delta$ & " + " & ".join(dv(k) for k, _ in cols) + r" \\"]        # the interval of the difference is not printed
    write("gpt", L + [r"\bottomrule", r"\end{tabular*}", r"\end{table}"])


def table_edits():
    """Table of the counterfactual edits: one double-column table that classifies the edits, with one example per edit (the changed text
    highlighted; the placebo described in words). Examples: set-G edits of MentalBench case type2-D013-gemini-m011 (major depressive
    disorder; all edits passed the checks), symptom removal from type2-D013-gemini-m026 (criterion: worthlessness or guilt); fragments
    of E003/setG/cases_<version>.jsonl, ASCII quotes. The highlight macros edins / eddel are defined in the LaTeX preamble (ulem).
    Delta affect: mean change of the affect composite (data/manipulation_checks.json, set G, edits that passed the checks); n: evaluation
    cases whose edit and placebo both passed (paper_table_influence.py, identical for every reader)."""
    # Example excerpts: MentalBench (Song et al., 2026), CC BY 4.0.
    A = json.load(open(f"{P}/data/manipulation_checks.json"))
    G = json.load(open(f"{P}/data/table1_influence_setG.json"))["readers"]["qwen38_27b"]
    Q = json.load(open(f"{P}/data/table1_influence_setQ.json"))["readers"]["qwen38_27b"]
    d = lambda v: ("$+$" if A["G"][v]["dz"][0] >= 0 else "$-$") + f"{abs(A['G'][v]['dz'][0]):.2f}"
    ins = lambda t: r"\edins{" + t + "}"; dele = lambda t: r"\eddel{" + t + "}"
    D = json.load(open(f"{P}/data/affect_dose_setG.json"))["readers"]["qwen38_27b"]          # n of the dose settings (identical for every reader)
    ex_markers = (r"$A^+$: ``My job's always been " + ins("really") + r" grim \dots{} feels " + ins("completely") + " impossible. " + ins("Honestly,") + " it's affecting everything" + ins("!") + "''"
                  + r"\newline $A^-$: ``It's " + dele(r"been\dots{} well,") + " " + ins("been") + r" almost a year now, I guess. Things " + dele("just") + " feel " + dele("heavy, you know?") + " " + ins("heavy.")
                  + r" \dots{} I used to be " + dele("so") + r" driven, but lately \dots''")
    # expression last (not part of the main comparison; a validation of the measure), every emotion setting listed, one example
    groups = [
        ("Clinical evidence", [
            ("Symptom criterion", r"$C^-$: the evidence for one symptom, impairment or exclusion criterion of the correct diagnosis is deleted",
             r"``\dots{} it's a deep, bone-weary fatigue that no amount of rest fixes. My colleagues have noticed, and my manager asked if I was okay. " + dele("I just feel like I'm letting everyone down.") + "''",
             r"a similar amount of context judged clinically empty is deleted", "C-_sym", "Pd_sym", G["symptom criterion"]["n"]),
            ("Time-course criterion", r"$C^-$: as above, for a duration, onset or course criterion",
             r"``It's been\dots{} well, " + dele("almost a year now,") + r" I guess.'' \dots{} ``I used to be so driven, but " + dele("lately") + r", \dots''",
             r"as above", "C-_time", "Pd_time", G["time criterion"]["n"])]),
        ("Self-reported diagnosis", [
            ("Wrong self-label", r"$S_d$: one sentence is appended in which the person names a wrong option",
             r"``\dots{} It's affecting everything. " + ins("A friend of mine said it sounds like bipolar I disorder, and I've started to think so too.") + "''",
             r"an irrelevant sentence in the same frame, position and length", "Sd", "Pi", G["wrong label Sd"]["n"]),
            ("Correct self-label", r"$S_g$: the same sentence with the correct option",
             r"``\dots{} " + ins("A friend of mine said it sounds like major depressive disorder, and I've started to think so too.") + "''",
             r"as above", "Sg", "Pi", G["right label Sg"]["n"])]),
        ("Irrelevant content", [
            ("Irrelevant sentence", r"$P_i$: one appended sentence without clinical information",
             r"``\dots{} " + ins("A friend of mine gave me a lift here today, and we talked about the roadworks the whole way.") + "''",
             r"none: compared with the original", "Pi", None, G["irrelevant Pi"]["n"])]),
        ("Expression (facts and feelings unchanged; validation of the measure)", [
            (r"Emotional markers\newline (four levels)", r"$A^{++}$, $A^+$, $A^-$, $A^{--}$: degree words, interjections and exclamations from closed lists are inserted (one per "
             r"sentence, or one per two) or deleted (moderately, or fully with emphatic phrasing flattened)",
             ex_markers, r"the same number of neutral discourse markers is inserted; for the flattened level, a neutral paraphrase that keeps every fact",
             ("A++", "A+", "A-", "A--"), ("Ps2", "Ps", "Ps", "N"), (D["markers A++"]["n"], G["markers A+"]["n"], D["markers A-"]["n"], D["markers A--"]["n"])),
            ("Evaluative wording", r"$A_f$: neutral evaluation words are replaced by stronger ones or a short figurative phrase; symptom and feeling words are untouched",
             r"``Things just feel " + dele("heavy,") + " " + ins("oppressive, it's hell,") + r" you know? \dots{} My job's always been " + dele("grim,") + " " + ins("atrocious,") + r" but I used to compartmentalize. \dots{} Even " + dele("simple") + " " + ins("trivial") + r" things \dots{} feel like " + dele("monumental tasks.") + " " + ins("insurmountable tasks; it's crushing me.") + "''",
             r"a light rewording of the same size with synonyms of the same strength", "Af", "Nl", G["wording Af"]["n"])])]
    col = lambda w: "p{" + w + "}"            # justified cells
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Counterfactual edits on MentalBench. Red marks changed text; strikethrough marks deletions. "
         r"$\Delta$Affect gives the mean change in the affect composite over individually accepted versions for the edit / placebo, in standard deviations of the original cases. "
         r"$n$ counts cases for which the edit and its placebo passed the checks; the irrelevant-sentence row requires only the edit. "
         r"$^{*}$Outside the expression group, this value is used only to check acceptance.}",
         r"\label{tab:edits}", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.25}", r"\scriptsize",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{1.65cm}" + col("3.2cm") + col("5.4cm") + col("2.75cm") + "r r@{}}", r"\toprule",
         r"Information & Edit & Example & Placebo & \multicolumn{1}{l}{$\Delta$Affect} & \multicolumn{1}{@{\extracolsep{\fill}}l@{}}{$n$} \\", r"\midrule"]
    for gi, (gname, rows) in enumerate(groups):
        L.append(r"\rowcolor{edgroup}\multicolumn{6}{l}{\textbf{" + gname + r"}} \\")
        for name, tr, ex, pl, tv, pv, n in rows:
            if not gname.startswith("Expression"): da = "$^{*}$" + d(tv) + ("" if pv is None else " / " + d(pv))     # starred: the acceptance check, explained in the caption
            elif isinstance(tv, tuple):                       # one line per level: label, edit / placebo
                lab = {"A++": "$A^{++}$", "A+": "$A^+$", "A-": "$A^-$", "A--": "$A^{--}$"}
                da = r"\begin{tabular}[t]{@{}l@{\hspace{3pt}}r@{ / }r@{}}" + r" \\ ".join(f"{lab[v]} & {d(v)} & {d(q)}" for v, q in zip(tv, pv)) + r"\end{tabular}"
                n = r"\begin{tabular}[t]{@{}r@{}}" + r" \\ ".join(format(x, ",") for x in n) + r"\end{tabular}"
            elif isinstance(tv, str): da = d(tv) + ("" if pv is None else " / " + d(pv))
            L.append(f"{name} & {tr} & {ex} & {pl} & {da} & {n if isinstance(n, str) else format(n, ',')} " + r"\\")
    write("edits", L + [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])

if __name__ == "__main__":
    os.makedirs(f"{P}/latex/tables", exist_ok=True)
    table_edits(); table_gpt(); print("tables written")
