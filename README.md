# Detecting Machine Learning Methodology in Inflation Research Abstracts

Code, splits and per-seed results for the paper  
**"Detecting Machine Learning Methodology in Inflation Research Abstracts: Classical Baselines, Duplicate Leakage and Decision Thresholds"**  
Bektur Asilov and Mekia Shigute Gaso, Computer Science Department, Ala-Too International University (2026).

The task: decide from an abstract whether an inflation study uses **machine learning** (label 1) or **classical econometrics** (label 0),
on the UCI *Inflation Research Abstracts Classification* benchmark (1,138 abstracts).

## Main results (test error, %, mean ± SEM over 10 seeds)

| Model | A, seeds 0–9 | A, seeds 100–109 | B, seeds 0–9 | B, seeds 100–109 |
|---|---|---|---|---|
| Tuned ensemble (TF-IDF LR, NB-SVM, SPECTER, MPNet; CV threshold) | 6.28 ± 0.34 | 6.21 ± 0.57 | 5.89 ± 0.38 | 5.85 ± 0.30 |
| NB-SVM (Wang & Manning, 2012) | 6.84 ± 0.50 | 7.82 ± 0.41 | 7.80 ± 0.49 | 6.95 ± 0.45 |
| MPNet embeddings + LR, CV threshold | 7.12 ± 0.47 | 7.09 ± 0.49 | 6.81 ± 0.63 | 6.74 ± 0.28 |
| CLIPPER (Kumar et al., 2026), reported | 6.9 ± 0.2 | | | |

Protocol **A** reproduces Kumar et al. (2026): raw data, stratified 25% test set, 750 training abstracts.
Protocol **B** removes 13 duplicate abstracts and trains on all 843 remaining abstracts.
Protocol **B750** removes duplicates but keeps 750 training abstracts, to separate the duplicate effect from the training-size effect.
Seeds 0–9 were used during development; seeds 100–109 were used only once, for confirmation.

## Repository layout

| Path | Content |
|---|---|
| `data/classified_abstracts.json` | the dataset (CC BY 4.0, see `data/README.md`) |
| `embeddings/` | SPECTER and all-mpnet-base-v2 sentence embeddings of all 1,138 abstracts (from `embed.py`) |
| `experiments.py` | all models and protocols of the paper |
| `stats_revision.py` | paired comparisons: Wilcoxon test, Nadeau–Bengio corrected resampled t-test, bootstrap CIs, seed ties |
| `screening_and_objective.py` | tuned ensemble at a 95%-recall operating point for literature screening, and with member hyperparameters tuned for accuracy instead of F1 (`results/results_screening.json`) |
| `crossref/fetch_years.py`, `crossref/analyse_years.py` | publication years for the DOIs from Crossref/DataCite (`crossref/doi_metadata.csv`) and the adoption analysis and publisher chi-square (`crossref/rq1_years.json`) |
| `merge_colab.py` | adds the Colab results (SciBERT, LLM) to `results_A.json` / `results_B.json` before the statistics |
| `embed.py` | recomputes the embeddings (needs `sentence-transformers`) |
| `notebooks/inflation_eda.ipynb` | exploratory data analysis, cleaning, baseline models and 10-fold cross-validation of 13 classifiers |
| `notebooks/extra_baselines_colab.ipynb` | fine-tuned SciBERT and zero-/few-shot LLM baselines (run on a GPU, e.g. Google Colab) |
| `results/results_<protocol>[_fresh].json` | mean ± SEM of every metric and the per-seed errors |
| `results/predictions_<protocol>[_fresh].json` | test-set row indices, true labels and predictions for every seed |
| `results/results_colab.json` | output of the Colab notebook: SciBERT and LLM metrics, per-seed errors and predictions (seeds 0–9, protocols A and B) |
| `results/stats_revision.json` | output of `stats_revision.py` |
| `results/label_check_author_subset20.csv` | the first author's blind check of 20 of these cases, initial and final answers |
| `results/label_check_50_errors.csv` | random sample of 50 misclassified abstracts (protocol B) with a label judgement and reason |

## Reproduce

```bash
pip install -r requirements.txt
python experiments.py A              # protocol A, seeds 0-9
python experiments.py B750           # duplicates removed, 750 training abstracts
python experiments.py B --fresh      # protocol B, fresh seeds 100-109
# run notebooks/extra_baselines_colab.ipynb on a GPU and put results_colab.json into results/
python merge_colab.py                # adds SciBERT and LLM rows to protocols A and B
python stats_revision.py             # statistical comparisons
```

A single model can be run by name, for example `python experiments.py A "NB-SVM (Wang & Manning)"`.
All hyperparameters and decision thresholds are chosen by cross-validation on the training part of each split; the test part is used once.
Predictions for protocol A on seeds 0–9 are not stored (that run predates saving predictions); rerun `python experiments.py A` to create them.

## Label check

The 50 errors in `results/label_check_50_errors.csv` were judged against the dataset's own label definition
(ML: the study uses or applies machine learning or AI methods). An AI assistant proposed the judgement and reason for each abstract. Summary: 23 questionable labels, 10 ambiguous, 17 genuine model errors.
The first author then judged a subset of 20 (all 10 ambiguous and 10 of the 23 questionable cases) from the abstract text alone,
without seeing the label or the AI judgement (`results/label_check_author_subset20.csv`, initial and final answers). Initial agreement was 4 of 20;
after the disagreements were discussed and 8 answers revised, the author confirmed all 10 questionable labels and judged the 10 ambiguous cases
as 4 questionable, 4 correct and 2 ambiguous.
These judgements are preliminary: the subset covers only cases the AI flagged, the initial agreement (4 of 20) was below chance,
answers were revised after discussion, and the 17 cases judged genuine model errors were not checked by a person.
A blind, independent judgement of all 50 errors by at least two people is needed before the label-noise estimate can be relied on.

## Licence and citation

Code: MIT licence. Data: CC BY 4.0, © the dataset author. Please cite the paper (see `CITATION.cff`) and the dataset.
