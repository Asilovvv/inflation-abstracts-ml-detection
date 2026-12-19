"""Merge the Colab baselines (fine-tuned SciBERT, zero-/few-shot Qwen2.5-7B-Instruct) into the protocol A and B results.
Run after experiments.py (which writes results/results_{A,B}.json) and before stats_revision.py.
Input: results/results_colab.json, written by notebooks/extra_baselines_colab.ipynb (same splits and seeds 0-9)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"
c = json.load(open(HERE / "results_colab.json"))
for tag in ["A", "B"]:
    path = HERE / f"results_{tag}.json"
    r = json.load(open(path))
    r.update(c["results"][tag])
    json.dump(r, open(path, "w"), indent=1)
    pp = HERE / f"predictions_{tag}.json"
    if pp.exists():
        p = json.load(open(pp))
        p.update(c["predictions"][tag])
        json.dump(p, open(pp, "w"))
print("merged SciBERT/LLM results into results_A.json and results_B.json")
