# Peptide Classification: Baselines and Experiments

Exploratory work on a Kaggle-style **binary classification of 17-residue peptides** (ROC-AUC). This repository holds the full experiment trail: k-mer baselines, protein-language-model embeddings, fine-tuning runs, overlap-graph smoothing and roughly 40 submission variants.

> Course project: Machine Learning (MLBA) Kaggle competition 2026. The cleaned final pipeline, which reaches CV AUC 0.846 and a public leaderboard score of 0.855, lives in [peptide-classification-plm-stacking](https://github.com/Niischay7/peptide-classification-plm-stacking).

| | |
|---|---|
| Training peptides | 25,528 (balanced: 12,764 per class) |
| Test peptides | 6,608 |
| Sequence length | 17 residues |

## The central data insight

The sequences are **sliding windows over longer proteins**: consecutive rows overlap by 16 residues, so labels are shared between windows from the same protein. Two consequences shape every experiment here:

- **Cross-validation must be blocked** over contiguous row ranges. Random k-fold leaks near-duplicate windows between train and validation and inflates the score badly.
- **Overlap is a signal.** Windows can be linked into protein segments by sequence matching (`shift()` finds the residue offset between two overlapping windows), and a peptide's score can be smoothed along that graph.

## What is in here

| Stage | Scripts | Approach |
|---|---|---|
| k-mer baseline | `solve.py` | TF-IDF character k-mers (3–5) → logistic regression, blended with a 5-mer-sharing kNN, then smoothed across overlapping test windows |
| Embeddings | `emb.py`, `ctx.py`, `ctx2.py` | ESM-2 pooled and per-position embeddings, plus context embeddings over reconstructed segments |
| Linear / head models | `final*.py`, `cv_esm.py`, `lp.py` | One-hot + embedding logistic regression, label-propagation experiments |
| Fine-tuning | `ft.py` | ESM-2 with a classification head (validation AUC ≈ 0.759 at 35M) |
| Stacking | `stack.py`, `v3.py` … `v18.py` | Successive versions of the overlap-graph feature set and stacker |
| Evaluation | `eval2.py`, `eval3.py`, `eval4.py`, `diag.py` | Blocked-CV harnesses and diagnostics |

`v3.py` through `v18.py` are the iterative versions: each adds features or changes the smoothing, and `submission_v*.csv` is the corresponding output. Keeping them makes the progression from a 0.75-AUC per-peptide model to the final overlap-aware stacker visible.

## Running it

```bash
pip install numpy pandas scikit-learn scipy lightgbm torch transformers
python solve.py        # k-mer + kNN baseline, writes submission.csv
python emb.py          # cache ESM-2 embeddings (esm_*.npy, not in the repo)
python v18.py          # latest stacker version
```

Cached embeddings and base-prediction matrices (`*.npy`, `*.npz`) exceed GitHub's file limit and are rebuilt by the embedding scripts.

**Tech:** Python · scikit-learn · PyTorch · Hugging Face Transformers (ESM-2) · LightGBM · SciPy
