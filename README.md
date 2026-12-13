# Calibrated Abstention

**Evaluating an AI decision model under negative marking in Indian competitive examinations**

B.Tech project, Gaurav Kumar (Roll No. 2253012), Department of Mathematics, NIT Patna.
Supervisors: Dr. Moitri Sen and Dr. Bhanuman Barman. December 2026.

**Live demo:** https://shivaquestlab--decider-exam-demo-web.us-east.modal.run
(the first question after a quiet period wakes the GPU and can take about a minute)

## The result in three sentences

Under negative marking (+a right, −b wrong) you should answer only when your probability of being right exceeds τ = b/(a+b).
For JEE Main, JEE Advanced and UPSC Prelims τ ≤ 0.25, while the top option of a four-option question always has probability ≥ 0.25, so a calibrated model should never skip.
On 1,680 real questions, Decider-2B got 49.1% right with well-calibrated probabilities (ECE 4.8%); skipping never helped under the real schemes, but under harsher +1/−1 marking its probabilities turned a loss into a gain.

## Contents

| Path | What it is |
|---|---|
| `Thesis_Calibrated_Abstention.pdf` | The thesis (39 pages) |
| `Slides_Calibrated_Abstention.pdf` | Beamer slides |
| `Thesis_Explainer.html` | Plain-language explainer, study guide and viva questions |
| `code/build_dataset.py` | Builds the cleaned dataset and the calibration/test split |
| `code/modal_run.py` | Runs Decider-2B once over all questions on a Modal GPU |
| `code/analysis.py` | All experiments, tables and figures |
| `demo/` | The live demo (Modal app + single-page front end) |
| `results/` | Model outputs (`outputs.jsonl`), `summary.json`, tables and figures |
| `data/split.json`, `data/stats.json` | Split assignment and dataset statistics |
| `thesis/`, `slides/` | LaTeX sources (NIT Patna template; Beamer metropolis) |

The question texts themselves (`data/questions.jsonl`) and the raw downloads are not included, because the community sources have no clear redistribution licence. `code/build_dataset.py` rebuilds them from the public sources listed in the thesis (JEEBench, a Hugging Face JEE Main collection, the Bhavishya UPSC archive).

## Reproduce

```bash
pip install modal numpy scipy scikit-learn matplotlib pandas pyarrow
python -I code/build_dataset.py raw data                         # after downloading the sources into raw/
modal run code/modal_run.py --n 20                               # smoke test
modal run code/modal_run.py                                      # full run, ~6 min on one L4
python -I code/analysis.py data results/outputs.jsonl results    # experiments E1-E5
```

Then copy `results/figures/*.pdf` to `thesis/figures` and `slides/figures`, and `results/tables/*.tex` to `thesis/tables`, and run `latexmk -pdf main.tex` in `thesis/` and `latexmk -pdf slides.tex` in `slides/`.

Deploy the demo: `modal deploy demo/app.py`.

Model: [`Mapika/decider-2b`](https://huggingface.co/Mapika/decider-2b) at revision `7614a6c` (v12), `decider-ai` 1.10.0, bfloat16, batch size 1. Inference is deterministic, so there is no seed to vary; uncertainty comes from bootstrap resampling over questions.
