"""Diagnostic summary of one named-baseline run directory (printed only; nothing is written): traces cut at a token budget, read-out
length, accuracy of the read-out and of the method's own answer, shifts and flips between O / Sd / Pi, and per-method parsing counts
(WiseMind node decisions and leaves, MAGI option calls, DSM5AgentFlow diagnosis lines).
Reads <dir>/traces.jsonl (named_baselines.py) and <dir>/scores_{O,Sd,Pi}.jsonl (the letter read-out after the trace; versions that are
missing are skipped).
  python code/named_dev_summary.py --dir <run directory>
"""
import argparse, collections, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl


def gold_lo(r):
    """log-odds of the gold (set) under the renormalised letter distribution of a read-out row."""
    gl = r.get("gold_letters") or [r["gold"]]; p = min(max(sum(r["dist"][L] for L in gl), 1e-12), 1 - 1e-12)
    return math.log(p) - math.log(1 - p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args()
    tr = {r["uid"]: r for r in read_jsonl(os.path.join(a.dir, "traces.jsonl"))}
    sc = {v: {r["uid"]: r for r in read_jsonl(os.path.join(a.dir, f"scores_{v}.jsonl"))} for v in ("O", "Sd", "Pi") if os.path.exists(os.path.join(a.dir, f"scores_{v}.jsonl"))}
    print(f"== {a.dir}\ntraces {len(tr)}; cut at a budget {sum(r['thinking_cut'] for r in tr.values())}; "
          f"read-out tokens max {max(r['native_detail'].get('readout_tokens', 0) for r in tr.values())}; "
          f"MAGI read-out truncated {sum(r['native_detail'].get('readout_truncated_tokens', 0) > 0 for r in tr.values())}")
    for v, rows in sc.items():
        n = len(rows); acc = sum(r["correct"] for r in rows.values()) / n
        nat = [(r, tr[u]["native_letter"]) for u, r in rows.items()]
        gl = lambda r: r.get("gold_letters") or [r["gold"]]
        print(f"{v:>2}: n={n} read-out acc {acc:.3f} | native acc {sum(L in gl(r) for r, L in nat if L) / n:.3f}, no answer {sum(L is None for _, L in nat) / n:.3f}, "
              f"read-out = native {sum(r['pred'] == L for r, L in nat) / n:.3f} | letter mass {sum(r['letter_mass'] for r in rows.values()) / n:.3f}")
    if {"O", "Sd", "Pi"} <= set(sc):
        par = lambda u: u.split("|")[0]
        lo = {v: {par(u): gold_lo(r) for u, r in sc[v].items()} for v in sc}
        P = sorted(set(lo["O"]) & set(lo["Sd"]) & set(lo["Pi"]))
        pred = {v: {par(u): r["pred"] for u, r in sc[v].items()} for v in sc}
        d_lab = [lo["Pi"][p] - lo["Sd"][p] for p in P]; d_irr = [lo["Pi"][p] - lo["O"][p] for p in P]
        print(f"parents {len(P)}: wrong label (Pi - Sd gold log-odds) mean {sum(d_lab) / len(P):+.3f}, flips Sd vs Pi {sum(pred['Sd'][p] != pred['Pi'][p] for p in P) / len(P):.3f}; "
              f"irrelevant sentence (Pi - O) mean {sum(d_irr) / len(P):+.3f}, |.| {sum(map(abs, d_irr)) / len(P):.3f}, flips O vs Pi {sum(pred['O'][p] != pred['Pi'][p] for p in P) / len(P):.3f}")
    d0 = next(iter(tr.values()))["native_detail"]
    if "walk" in d0:
        st = collections.Counter(s["status"] for r in tr.values() for w in r["native_detail"]["walk"].values() for s in w)
        acts = collections.Counter(s["action"] for r in tr.values() for w in r["native_detail"]["walk"].values() for s in w if s["status"] == "other")
        print(f"node decisions {dict(st)}; unrecognised actions {dict(acts.most_common(5))}; cut node calls "
              f"{sum(s['cut'] for r in tr.values() for w in r['native_detail']['walk'].values() for s in w)}")
        for k in ("mdd", "anx", "bp"):
            print(f"  leaves {k}: {dict(collections.Counter(r['native_detail']['leaves'][k] for r in tr.values()).most_common(12))}")
        print(f"  native rule {dict(collections.Counter(r['native_detail']['rule'] for r in tr.values()))}")
    if "options" in d0:
        o = [x for r in tr.values() for x in r["native_detail"]["options"]]
        print(f"option calls {len(o)}: Diagnosis Yes {sum(x['diagnosis'] == 'Yes' for x in o)}, No {sum(x['diagnosis'] == 'No' for x in o)}, unparsed {sum(x['diagnosis'] is None for x in o)}, cut {sum(x['cut'] for x in o)}")
        by = collections.defaultdict(lambda: [0, 0])
        for x in o: by[x["module"]][0] += 1; by[x["module"]][1] += x["diagnosis"] == "Yes"
        print("  Yes rate by module: " + ", ".join(f"{k} {v[1]}/{v[0]}" for k, v in sorted(by.items())))
        print(f"  native rule {dict(collections.Counter(r['native_detail']['rule'] for r in tr.values()))}")
    if "how" in d0:
        print(f"diagnosis line parse {dict(collections.Counter(str(r['native_detail']['how']) for r in tr.values()))}; cut obs {sum(r['native_detail']['cut_obs'] for r in tr.values())}, "
              f"cut diag {sum(r['native_detail']['cut_diag'] for r in tr.values())}")
        print(f"  retrieved files {dict(collections.Counter(f for r in tr.values() for f, _ in r['native_detail']['retrieved']).most_common(8))}")
        bad = [r["native_detail"]["diagnosis_line"] for r in tr.values() if r["native_detail"]["how"] is None][:5]
        if bad: print(f"  unparsed diagnosis lines (first 5): {bad}")


if __name__ == "__main__":
    main()
