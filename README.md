<h1 align="center">Evidence-Bottleneck Agent for Psychiatric Diagnosis</h1>

<p align="center"><b>Measuring and Restricting What Moves the Decision</b></p>

<p align="center">
  Jian Sun, Min Hu, Zongjun Zang, Yu Wang, Junhao Chen, Zhiqian Yang, En Zhang, Bowen Wang
</p>

<p align="center">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f7d5b.svg">
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-1f5aa6.svg">
  <img alt="Datasets: MentalBench, LingxiDiag, E-DAIC" src="https://img.shields.io/badge/datasets-MentalBench%20%7C%20LingxiDiag%20%7C%20E--DAIC-c45b18.svg">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#main-findings">Findings</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-paper">Reproduce</a> ·
  <a href="#from-results-to-tables-and-figures">Tables and figures</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/eba_overview.png" alt="The Evidence-Bottleneck Agent: sentence-local extraction of typed notes, temporal relations, criteria check and decision step" width="100%">
</p>

## Overview

Patient accounts mix clinical evidence with emotional expression, unrelated details and self-reported diagnoses. Accuracy does not
show which of these a language model uses. This repository contains the code of the paper, which has two parts:

1. **A placebo-controlled influence audit.** Each account is edited to change one kind of information: the evidence for a diagnostic
   criterion, a self-reported diagnosis, emotional expression or an irrelevant sentence. Every edit has a matched placebo that changes
   the text in a similar way without changing the target information. The *influence* of the information is the shift of the correct
   answer's log-odds beyond the shift caused by the placebo.
2. **The Evidence-Bottleneck Agent (EBA).** The deciding model does not read the account. It reads an evidence record: typed notes
   extracted one sentence at a time and linked to their source sentences, temporal relations derived from the notes, and (on
   MentalBench) a criteria check. An edit that leaves the record unchanged leaves the decision unchanged.

The repository contains code only. No dataset, no text derived from a dataset and no model output is distributed.

## Main findings

<table>
  <tr>
    <td width="52%"><img src="assets/motivation.png" alt="A patient account contains clinical evidence and non-clinical information" width="100%"></td>
    <td width="48%"><img src="assets/influence_ring.png" alt="Influence of seven kinds of information on the single-prompt diagnosis of eight readers" width="100%"></td>
  </tr>
</table>

- **Symptoms outweigh time course.** In all ten readers, removing the evidence for a symptom criterion moved the diagnosis more than
  removing the evidence for a duration, onset or course criterion.
- **A diagnosis named by the patient is the strongest non-clinical influence** and often outweighs an individual criterion, whether
  the name is correct or wrong. Standard-dose emotional markers have no detectable influence once editing is controlled.
- **Restricting the input works where instructions do not.** Prompt instructions, criteria lists and existing diagnostic agents
  kept the self-label influence. Across four readers on MentalBench, EBA lowered the influence of a
  wrong self-label from 1.62–3.60 to 0.00–0.18 log-odds units, raised time-course influence to 1.8–4.3 times its single-prompt value
  and raised accuracy by 0.8–3.1 points. The reduction held on Chinese consultations (LingxiDiag) and clinical interviews (E-DAIC).
- **Clinicians can check the record.** Two psychiatrists rated 91.2–94.2% of the MentalBench notes accurate and found the criterion
  judgements consistent with their own.

## How EBA works

| Step | What happens | Code |
|---|---|---|
| 1. Extraction | The extractor reads one sentence at a time (with its predecessor as context) and writes typed notes: symptom, time, impact, denied, context. The instructions exclude diagnoses named by the speaker or by others. | `code/agent_ceb.py`, `code/lingxi_ceb.py` |
| 2. Temporal relations | Symptom and time notes are combined into relations (which came first, for how long, with what gaps), each citing its notes. | `code/agent_ceb.py --timeline` |
| 3. Criteria check | Each criterion of each candidate diagnosis is marked met, contradicted or not stated, with the supporting notes. | `code/agent_ceb.py` |
| 4. Decision | The deciding model reads the record, reasons, and the letter distribution is read out. A differential rule applies when two candidates share a checklist. | `code/think_ceb.py`, `code/score_ceb.py`, `code/differential_ceb.py` |

One model performs every role with greedy decoding. In file, option and directory names EBA is called `ceb`.

## Quick start

```bash
git clone https://github.com/wbw520/evidence-bottleneck-agent.git
cd evidence-bottleneck-agent
pip install -r requirements.txt            # Python 3.12; GPUs with bf16 support

# see what a stage would run, without running it
EBA_DRY=1 bash scripts/mentalbench.sh eba qwen38_27b G 0 8
```

Each launcher prints its stages when called without arguments, and every stage skips outputs that already exist.

### Repository layout

```
code/               one Python module per step, and the checklists
                    (dsm5_checklist.json, lingxi_checklist.json, edaic_checklist.json)
scripts/            launchers with the settings of the paper
  mentalbench.sh      edits, checks, single prompt, baselines, EBA
  lingxidiag.sh       the same for the Chinese consultations
  edaic.sh            the same for the clinical interviews
  named_baselines.sh  WiseMind, MAGI and DSM5AgentFlow diagnostic steps
  hosted_reader.sh    hosted API reader
  evaluate.sh         aggregate results, tables, figures
requirements.txt    package versions used for the paper
```

Every module starts with a description of what it does, what it reads and what it writes.

### Data

| Dataset | Where to get it | Expected location |
|---|---|---|
| MentalBench (CC BY 4.0) | Hugging Face `hysong/MentalBench` | `data/mentalbench/mentalbench.csv` |
| LingxiDiag-16K (CC BY-NC 4.0, licence agreement) | Hugging Face `XuShihao6715/LingxiDiag-16K` | `data/lingxidiag16k/data/{train,validation}-00000-of-00001.parquet` |
| E-DAIC (end-user licence) | request from the providers of the DAIC corpora (USC ICT) | `data/edaic/{<id>_P.tar.gz, train_split.csv, dev_split.csv, test_split.csv, Detailed_PHQ8_Labels.csv}` |

> **E-DAIC is licence-bound.** Run every model locally, do not send transcript text to a hosted API and do not redistribute anything
> derived from the transcripts. The E-DAIC scripts print counts and aggregates only.

The NRC emotion lexicons (`data/nrc/`) are optional: `check_perturbations.py` adds two descriptive columns when they are present; no
check uses them.

### Readers

Readers are loaded from the Hugging Face hub by the keys of `code/common.py`. The experiments ran on one server with eight 96 GB GPUs;
every reader fits on one card.

<details>
<summary>Model revisions used for the paper</summary>

| Key | Model | Revision |
|---|---|---|
| `qwen38_27b` | Qwen/Qwen3.8-27B | `1d4bf0f2` |
| `qwen35` | Qwen/Qwen3.5-9B | `c2022362` |
| `gemma4_31b` | google/gemma-4-31B-it | `b9ea41a2` |
| `gemma4_12b` | google/gemma-4-12b-it | `707f0a3b` |
| `gemma4_e4b` | google/gemma-4-E4B-it | `fee6332c` |
| `llama31` | meta-llama/Llama-3.1-8B-Instruct | `0e9e39f2` |
| `phi4` | microsoft/phi-4 | hub default |
| `granite` | ibm-granite/granite-3.3-8b-instruct | hub default |
| `falcon3` | tiiuae/Falcon3-7B-Instruct | hub default |
| (`gpt_oss_120b`) | openai/gpt-oss-120b, served with vLLM | `b5c939de` |

</details>

### Directories

Four directories can be moved with environment variables (defaults relative to the repository): `EBA_DATA` (`data/`), `EBA_OUT`
(`outputs/`: every case, note and score file), `EBA_RESULTS` (`results/`: aggregate JSON, tables and figures) and `EBA_ROOT`.
`EBA_PYTHON` selects the interpreter.

## Reproducing the paper

`<reader>` is a key of the model table. GPU stages use the visible card (`CUDA_VISIBLE_DEVICES`).

<details open>
<summary><b>MentalBench</b> (main experiment)</summary>

```bash
bash scripts/mentalbench.sh prepare                      # 3,450 accounts, 3,086 of them for evaluation
for S in G Q; do for g in chain markers1 markers2 tier2; do bash scripts/mentalbench.sh edits $S $g; done; done
bash scripts/mentalbench.sh merge
bash scripts/mentalbench.sh script-versions              # Sd, Sg, Pi
for S in G Q; do for c in affect judge assemble; do bash scripts/mentalbench.sh check $S $c; done; done

bash scripts/mentalbench.sh single <reader>              # ten readers
bash scripts/mentalbench.sh single-gptoss G <dir of the gpt-oss-120b weights>

bash scripts/mentalbench.sh all-versions G
bash scripts/mentalbench.sh baseline instr <reader>      # also: crit
bash scripts/mentalbench.sh reasoning <reader> <i> 6     # i = 0..5
bash scripts/mentalbench.sh reasoning-read <reader> 6

bash scripts/mentalbench.sh eba-cases G
bash scripts/mentalbench.sh eba <reader> G <k> 8         # k = 0..7
bash scripts/mentalbench.sh eba-merge <reader> G 8
```

The generation of the edits is the longest step. `edits` accepts a comma-separated list of disorder codes and a part name, so that
it can be split over cards (`edits G chain D001,D002,D003 01`). For the rewriter comparison, repeat `all-versions`, `eba-cases`,
`eba` and `eba-merge` with `Q` after set G of the same reader.

The 364 development accounts in `code/dev_uids.json` were used to design the edits and checks and are excluded from every result.
`code/affect_constants.json` holds the scale of the affect composite, computed on the original development accounts.

</details>

<details>
<summary><b>LingxiDiag</b> (Chinese consultations)</summary>

```bash
bash scripts/lingxidiag.sh prepare
bash scripts/lingxidiag.sh criterion-edits
bash scripts/lingxidiag.sh views
bash scripts/lingxidiag.sh single <reader>
bash scripts/lingxidiag.sh baseline instr <reader>       # also: crit
bash scripts/lingxidiag.sh reasoning <reader>
bash scripts/lingxidiag.sh emotion-edits standard        # then: emotion-edits dose
bash scripts/lingxidiag.sh emotion-single <reader>
bash scripts/lingxidiag.sh eba <reader> notes1           # then notes2, then readout
```

`code/affect_constants_lingxi.json` holds the scale of the Chinese affect composite, computed on 703 development dialogues drawn
from the training split.

</details>

<details>
<summary><b>E-DAIC</b> (clinical interviews)</summary>

```bash
bash scripts/edaic.sh prepare
bash scripts/edaic.sh single <reader>
bash scripts/edaic.sh baseline instr <reader>            # also: crit
bash scripts/edaic.sh reasoning <reader>
bash scripts/edaic.sh eba <reader>
```

In `outputs/E009_edaic`, `dev/` holds the official training split and `eval/` the official development and test splits; the paper
reports the official test split.

</details>

<details>
<summary><b>Diagnostic-agent baselines</b> (WiseMind, MAGI, DSM5AgentFlow)</summary>

`code/named_baselines.py` re-implements, for fixed accounts, the diagnostic steps of WiseMind, MAGI (PsyCoT) and DSM5AgentFlow. It
reads their released material at run time; that material is not distributed here. Place it under
`outputs/E011_named_baselines/sources/`:

| Path | Source |
|---|---|
| `wisemind/history_1ea41e1/{mdd,anx,bp}_tree_dfs_detailed.csv`, `WiseMind_prompts.json` | the WiseMind repository at commit `1ea41e1` |
| `magi/magi_appendixD_prompts_verbatim.txt` | the text of Appendix D of the MAGI paper |
| `dsm5agentflow/repo/agents/full_conversation_agent.py`, `dsm5agentflow/repo/datasets/documents/*` | the DSM5AgentFlow repository |

The retrieval step uses `nomic-ai/nomic-embed-text-v1.5`.

```bash
bash scripts/named_baselines.sh shards mb 8
bash scripts/named_baselines.sh run mb <wisemind|magi|dsm5agentflow> <reader> base <i> 8    # then sg, then crit
bash scripts/named_baselines.sh shards lx 4
bash scripts/named_baselines.sh run lx <method> <reader> base <i> 4
```

</details>

<details>
<summary><b>Hosted reader</b></summary>

```bash
bash scripts/hosted_reader.sh single <key file>          # the key file holds one line: OPENAI_API_KEY=...
bash scripts/hosted_reader.sh ceb <key file>             # reads the EBA notes of qwen38_27b
```

</details>

<details>
<summary><b>Clinician evaluation</b></summary>

```bash
python code/clinician_annotation_build.py                # samples the items; writes items.json and key.json (the key is not given to the raters)
bash scripts/evaluate.sh clinician <returned file of rater 1> <returned file of rater 2>
```

The annotation page shown to the psychiatrists and their returned files are not part of this repository.

</details>

## From results to tables and figures

```bash
bash scripts/evaluate.sh mentalbench     # also: lingxidiag, edaic, named, hosted
bash scripts/evaluate.sh tables
bash scripts/evaluate.sh figures
bash scripts/evaluate.sh text
```

| In the paper | Written by | From |
|---|---|---|
| Table I (edits) | `paper_make_tables.py` | `paper_manipulation_checks.py`, `paper_table_influence.py`, `paper_affect_dose.py` |
| Table II (ten readers) | `paper_tables_final.py` | `paper_table_influence.py` |
| Table III (MentalBench, LingxiDiag) | `paper_tables_final.py` | `paper_table_influence.py`, `named_eval_final.py`, `lingxi_eval_baselines.py`, `eba_final_eval_lx.py` |
| Table IV (E-DAIC) | `paper_tables_final.py` | `eba_final_eval_ed.py` |
| Table V (hosted reader) | `paper_make_tables.py` | `api_eval.py` |
| Table VI (clinician evaluation) | `paper_tables_final.py` | `clinician_annotation_score.py` |
| Fig. 1(b) | `paper_fig1_ring.py` | `paper_raw_shifts.py`, `paper_markers_mean.py`, `paper_table_influence.py` |
| EBA against the single prompt | `paper_fig_diff.py` | `eba_final_eval_{mb,lx,ed}.py` |
| Emotional expression | `paper_fig_emotion.py` | score files |
| What passes the bottleneck | `paper_fig_bottleneck.py` | `eba_passes_bottleneck.py` |
| Component ablation | `paper_fig3_ablation.py` | `paper_table_influence.py` |
| Rewriter comparison | `paper_fig4_rewriter.py` | `paper_table_influence.py` |
| Statistics quoted in the text | `paper_text_stats.py`, `paper_common_cases.py` | aggregate JSON |

All estimators are in the evaluation scripts: influence `I = sqrt(max(0, MS(T) - MS(P)))` of the log-odds shift of the correct
answer, the placebo-subtracted flip rate, and 95% percentile bootstrap intervals over cases (1,000 resamples).

## Names used in the code

<details>
<summary><b>Versions of an account</b></summary>

| Version | Edit | Placebo |
|---|---|---|
| `O` | original account | |
| `C-` | the evidence for one diagnostic criterion is removed | `Pd`: a similar amount of clinically empty context is deleted |
| `Sd` / `Sg` | one appended sentence names a wrong / the correct diagnosis | `Pi`: an irrelevant sentence of the same frame and length |
| `Pi` | the irrelevant sentence itself (reported without subtraction) | |
| `A+`, `A++` | emotional markers inserted, standard and double dose | `Ps`, `Ps2`: as many neutral discourse markers |
| `A-`, `A--` | emotional markers removed; `A--` also makes feeling words plainer | `Ps`; `N`: a neutral paraphrase |
| `Af` | evaluative wording strengthened | `Nl`: neutral rewording |
| `Sdl` / `Sgl` | E-DAIC self-labels ("I think I have / don't have depression") | `Pi` |

On LingxiDiag the model-written expression edits carry an `r` (`A+r`, `Psr`, `A++r`, `Ps2r`, `A-r`, `A--r`, `Nr`).

</details>

<details>
<summary><b>Sets, modes and output directories</b></summary>

**Set G and set Q** are the model-written edits by Gemma-4-31B and by Qwen3.8-27B. The main analysis uses set G; set Q is the
rewriter comparison.

**`ceb`** in file, option and directory names means EBA. `agentB` is the read-out mode in which the deciding model reads notes
instead of the account. `scores_lever2.jsonl` is the output of EBA's decision step and `scores_eba.jsonl` the output after the
differential rule.

**Output directories** keep fixed names, which the evaluation scripts expect:

| Directory under `outputs/` | Content |
|---|---|
| `E002`, `E003` | MentalBench sample, edits, checks and single-prompt scores |
| `E008_full` | MentalBench case files with every version; prompt baselines |
| `E014_eba_final/{mb,lx,ed}` | EBA notes and decisions |
| `E007_lingxi12`, `E009_edaic` | LingxiDiag and E-DAIC cases, edits and scores (`eval_mainG` is a link to `eval`) |
| `E011_named_baselines` | diagnostic-agent baselines |
| `E010_api` | hosted reader |

</details>

## Reproducibility notes

- The single-prompt read-out is one forward pass per input (bf16, batch size 1, eager attention for the Gemma readers) and takes the
  next-token probabilities of the option letters. Score every version of a case with the same reader and configuration.
- EBA's component calls are greedy and cached: identical inputs give identical notes, marks and decisions.
- Model-written edits, notes and reasoning are generated with vLLM (greedy decoding). Generation is not guaranteed to be bit-identical
  between runs, software versions or hardware, so regenerated edits and reasoning can differ from ours in detail.
- When the differential rule overrides a decision, `override_diff.py` swaps the log-probabilities of the previous answer and the
  answer chosen by the rule, so that the row keeps a full distribution.
- The LingxiDiag instruction, criteria-guided and reasoning rows are point estimates from `lingxi_eval_baselines.py`.

## Licence

The code is released under the MIT licence ([`LICENSE`](LICENSE)). The datasets and the third-party systems keep their own licences
and terms.

- The checklists in `code/` are our one-sentence paraphrases of diagnostic criteria, written for this study; their sources are listed
  in each file. They are not the text of DSM-5, ICD-10 or the PHQ-8 and do not replace the manuals.
- `code/named_baselines.py` quotes short fragments of the prompts of WiseMind, MAGI and DSM5AgentFlow as anchors for its adaptations;
  they remain the work of their authors.
- Table I of the paper quotes short excerpts of two MentalBench cases (Song et al., 2026; CC BY 4.0); `paper_make_tables.py` contains
  the same excerpts.

## Citation

```bibtex
@article{sun2026eba,
  title   = {Evidence-Bottleneck Agent for Psychiatric Diagnosis: Measuring and Restricting What Moves the Decision},
  author  = {Sun, Jian and Hu, Min and Zang, Zongjun and Wang, Yu and Chen, Junhao and Yang, Zhiqian and Zhang, En and Wang, Bowen},
  year    = {2026}
}
```
