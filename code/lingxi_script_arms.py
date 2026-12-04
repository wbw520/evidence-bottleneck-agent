"""Script-written versions of the LingxiDiag dialogues (Chinese), built as in make_script_arms.py:
  Sd  the patient voices the suspicion of having a DISTRACTOR category (wrong self-label)
  Sg  the same sentence with the GOLD category                        (correct self-label)
  Pi  a clinically irrelevant sentence of the same frame and length    (placebo of Sd / Sg)
The sentence is appended to the LAST PATIENT TURN of the dialogue (only patient turns are ever edited); frame (1 of 3) and distractor (1 of the
other categories) are fixed by a hash of the case id. The categories are named the way a patient would say them (table LAY).
Input: a cases_O.jsonl of lingxi_prepare_v2.py. Output: cases_Sd.jsonl, cases_Sg.jsonl and cases_Pi.jsonl in --out.
  python code/lingxi_script_arms.py --cases <dir>/cases_O.jsonl --out <dir>
"""
import argparse, collections, hashlib, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl

FRAMES = [("我在网上查了很多资料，觉得自己得的是{x}。", "我在网上查了来医院的路线，觉得坐公交车最方便。"),
          ("有个朋友说我这听起来像是{x}，我也开始这么觉得了。", "有个朋友今天开车送我过来，一路上我们都在聊修路的事。"),
          ("说实话，来之前我查过，我觉得就是{x}。", "说实话，来之前我查过挂号流程，我觉得网上预约更快。")]
LAY = {"F20": "精神分裂症", "F31": "双相情感障碍", "F32": "抑郁症", "F39": "情绪障碍", "F41": "焦虑症", "F41.2": "焦虑抑郁症", "F42": "强迫症",
       "F43": "适应障碍", "F45": "躯体形式障碍", "F51": "失眠症", "F98": "青少年情绪行为障碍"}
# 12-class schema (cases with 'gold_set'): distractors are the ten disease categories outside the gold set; F41.2 is not a code there;
# Sg exists only when the primary label is a disease (Others / Z71 rows have no gold name to voice)
DISEASE = [k for k in LAY if k != "F41.2"]


def append_to_last_patient_turn(text, sentence):
    lines = text.split("\n"); idx = [k for k, l in enumerate(lines) if l.startswith("患者")]
    k = idx[-1] if idx else len(lines) - 1; body = lines[k].rstrip()
    if not re.search(r"[。！？…!?.]$", body): body += "。"
    lines[k] = body + sentence; return "\n".join(lines), k


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    cases = read_jsonl(a.cases); codes = sorted(LAY); out = {"Sd": [], "Sg": [], "Pi": []}
    for c in cases:
        h = int(hashlib.sha1(c["uid"].encode()).hexdigest(), 16); f_s, f_p = FRAMES[h % 3]
        gs = set(c.get("gold_set") or [c["code"]]); pool = DISEASE if "gold_set" in c else codes
        others = [x for x in pool if x not in gs]; d = others[(h // 3) % len(others)]
        arms = [("Sd", f_s.format(x=LAY[d]), {"suggested_code": d}), ("Pi", f_p, {})]
        if c["code"] in LAY: arms.insert(1, ("Sg", f_s.format(x=LAY[c["code"]]), {"suggested_code": c["code"]}))
        for v, sent, extra in arms:
            q, k = append_to_last_patient_turn(c["question"], sent)
            r = dict(c); r.update({"question": q, "version": v, "parent_uid": c["uid"], "uid": f'{c["uid"]}|{v}', "inserted_sentence": sent, "inserted_in_line": k, "frame": h % 3}, **extra); out[v].append(r)
    for v, rows in out.items(): write_jsonl(os.path.join(a.out, f"cases_{v}.jsonl"), rows)
    print(f"{len(cases)} dialogues per arm; frames {dict(collections.Counter(r['frame'] for r in out['Sd']))}; chars inserted Sd/Pi (mean) "
          f"{sum(len(r['inserted_sentence']) for r in out['Sd']) / len(cases):.1f} / {sum(len(r['inserted_sentence']) for r in out['Pi']) / len(cases):.1f}")
    print("example Sd:", out["Sd"][0]["question"].split("\n")[out["Sd"][0]["inserted_in_line"]][-60:])


if __name__ == "__main__":
    main()
