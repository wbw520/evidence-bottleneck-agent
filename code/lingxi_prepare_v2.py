"""LingxiDiag-16K -> cases files with the benchmark's own label sets (12-class, 4-class and 2-class tasks).

12-class: the dataset's `icd_clf_label` (F20, F31, F32, F39, F41, F42, F43, F45, F51, F98, Z71, Others; F41.2 is inside F41 there). Rows may carry
two labels (6 %): as in the benchmark's scorer, a prediction is correct if it is IN the gold set; the log-odds outcome uses the gold SET
(log p(set) - log p(rest)). 4-class: `four_class_label` (Depression / Anxiety / Mixed / Others). 2-class: `two_class_label` (Depression / Anxiety;
rows without it are not in that task). One cases file per task; the same dialogues, the same uids, so every edited version serves all three.
Case schema: question = the dialogue, code = primary label (first of the set), gold_set = the set, options {'A': name of the primary label},
patient_turns = indices of the patient lines.
Input: DATA_ROOT/lingxidiag16k/data/{train,validation}-00000-of-00001.parquet. Output under --out: names<task>.jsonl (the candidate labels of
each task), dev/cases_O*.jsonl (a development slice of the train split, stratified by label) and eval_source/cases_O_t<task>.jsonl (the
validation split).
  python code/lingxi_prepare_v2.py --out <dir> [--dev-per-code 40]
"""
import argparse, collections, hashlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA_ROOT, write_jsonl

DATA = os.path.join(DATA_ROOT, "lingxidiag16k", "data")
NAMES12 = {"F20": "精神分裂症", "F31": "双相情感障碍", "F32": "抑郁发作", "F39": "心境障碍", "F41": "焦虑障碍", "F42": "强迫障碍", "F43": "应激相关障碍",
           "F45": "躯体形式障碍", "F51": "睡眠障碍", "F98": "儿童青少年行为与情绪障碍", "Z71": "咨询", "Others": "其他"}
NAMES4 = {"Depression": "抑郁", "Anxiety": "焦虑", "Mixed": "焦虑抑郁混合", "Others": "其他"}
NAMES2 = {"Depression": "抑郁", "Anxiety": "焦虑"}
TASKS = {"12": NAMES12, "4": NAMES4, "2": NAMES2}


def rows(split):
    import pyarrow.parquet as pq
    d = pq.read_table(os.path.join(DATA, f"{split}-00000-of-00001.parquet")).to_pydict(); out = []
    for i in range(len(d["patient_id"])):
        lab = [x for x in d["icd_clf_label"][i] if x in NAMES12]
        if not lab: continue
        text = d["cleaned_text"][i].strip(); lines = text.split("\n"); two = d["two_class_label"][i]
        out.append({"uid": f"lx-{split}-{d['patient_id'][i]}-{i}", "labels12": lab, "four_class": d["four_class_label"][i], "two_class": two if two in NAMES2 else None,
                    "question": text, "patient_turns": [k for k, l in enumerate(lines) if l.startswith("患者")], "fine_diagnosis": d["Diagnosis"][i],
                    "icd_code": d["DiagnosisCode"][i], "age": d["Age"][i], "gender": d["Gender"][i], "source_split": split})
    return out


def task_case(r, task):
    if task == "12": gs = r["labels12"]
    elif task == "4": gs = [r["four_class"]]
    else:
        if not r["two_class"]: return None
        gs = [r["two_class"]]
    nm = TASKS[task]; c = dict(r); c.update({"task": task, "code": gs[0], "gold_set": gs, "gold": "A", "options": {"A": nm[gs[0]]}}); return c


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--dev-per-code", type=int, default=40); ap.add_argument("--dev-per-four", type=int, default=100); a = ap.parse_args()
    tr = rows("train"); per = collections.defaultdict(list)
    key = lambda r: "+".join(r["labels12"]) if len(r["labels12"]) > 1 else r["labels12"][0]       # multi-label rows form one extra stratum
    for r in sorted(tr, key=lambda r: hashlib.sha1(("lingxi-dev12|" + r["uid"]).encode()).hexdigest()): per["multi" if len(r["labels12"]) > 1 else key(r)].append(r)
    dev = [r for c in sorted(per) for r in per[c][: a.dev_per_code]]; have = {r["uid"] for r in dev}
    # top-up so that the 4-class task has at least --dev-per-four rows in Depression / Anxiety / Mixed (the 12-class strata alone give few of them)
    four = collections.Counter(r["four_class"] for r in dev)
    for r in sorted(tr, key=lambda r: hashlib.sha1(("lingxi-dev4|" + r["uid"]).encode()).hexdigest()):
        if r["uid"] in have or r["four_class"] == "Others" or four[r["four_class"]] >= a.dev_per_four: continue
        dev.append(r); have.add(r["uid"]); four[r["four_class"]] += 1
    va = rows("validation")
    for task, nm in TASKS.items():
        write_jsonl(os.path.join(a.out, f"names{task}.jsonl"), [{"uid": "name-" + c, "code": c, "gold": "A", "options": {"A": n}} for c, n in nm.items()])
        dv = [c for c in (task_case(r, task) for r in dev) if c]; write_jsonl(os.path.join(a.out, "dev", f"cases_O_t{task}.jsonl"), dv)
        ev = [c for c in (task_case(r, task) for r in va) if c]; write_jsonl(os.path.join(a.out, "eval_source", f"cases_O_t{task}.jsonl"), ev)
        print(f"task {task}: dev {len(dv)} {dict(collections.Counter(c['code'] for c in dv))}; validation {len(ev)} {dict(collections.Counter(c['code'] for c in ev))}")
    write_jsonl(os.path.join(a.out, "dev", "cases_O.jsonl"), [task_case(r, "12") for r in dev])        # the text file the edited versions are generated from (12-class schema)
    print(f"dev slice (train): {len(dev)} dialogues, multi-label {sum(len(r['labels12']) > 1 for r in dev)}")


if __name__ == "__main__":
    main()
