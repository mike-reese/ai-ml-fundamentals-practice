# ai-ml-fundamentals-practice

Exercises and experiments written in Python and PyTorch while studying machine learning and information retrieval fundamentals.

Reps are focused exercises that implement one mechanism from scratch and verify it against a reference library. Experiments test empirical hypotheses on real datasets.

## Reps

| Rep | Mechanism | Level | Status | Checked against |
| --- | --- | --- | --- | --- |
| [F01-1-L1](reps/F01-1-L1_matrix_multiplication/README.md) | Matrix multiplication from loops, with batch broadcasting | 1 | complete | `torch.matmul` |
| [F01-2-L1](reps/F01-2-L1_softmax/README.md) | Stable softmax along a chosen axis | 1 | complete | `torch.softmax` |
| [F02-1-L1](reps/F02-1-L1_SGD_step/README.md) | Linear-model MSE gradients from their formulas; one SGD step on a list of parameters; one mini-batch epoch | 1 | complete | `torch.nn.functional.mse_loss` with `backward()`, `torch.optim.SGD` |
| [F03-1-L1](reps/F03-1-L1_binary_cross_entropy/README.md) | Logistic regression: stable sigmoid, binary cross-entropy from the logits, its gradient; 500 full-batch SGD steps | 1 | complete | `torch.nn.BCEWithLogitsLoss`, `torch.nn.Linear`, `torch.optim.SGD` |
| [F03-2-L1](reps/F03-2-L1_cross_entropy/README.md) | Softmax cross-entropy from the logits and its gradient; gradients of a linear classifier and of a candidate scorer with one shared weight; full-batch SGD training of both | 1 | complete | `torch.nn.CrossEntropyLoss`, `torch.nn.Linear`, `torch.optim.SGD` |
| [F03-3-L1](reps/F03-3-L1_hidden_layer_mlp/README.md) | One-hidden-layer MLP with ReLU: forward pass and backward pass by hand (the four parameter gradients, the ReLU mask); 1,000 full-batch SGD steps beside a single-layer baseline | 1 | complete | `torch.nn.Sequential(nn.Linear, nn.ReLU, nn.Linear)`, `torch.nn.BCEWithLogitsLoss`, `torch.optim.SGD` with autograd |
| [F04A-L1](reps/F04A-L1_fit_standardizer/README.md) | Standardization fitted on the training set; group-split check | 1 | complete | `sklearn.preprocessing.StandardScaler` |
| [F04B-L1](reps/F04B-L1_classification_metrics/README.md) | Confusion matrix, per-class precision, recall, F1, macro-F1 and log loss | 1 | complete | `sklearn.metrics.precision_recall_fscore_support`, `f1_score`, `log_loss` |
| [F04C-L1](reps/F04C-L1_L2_regularization/README.md) | One optimizer step with L2 regularization; model selection on the validation set | 1 | complete | `torch.optim.SGD(weight_decay=...)`, `numpy.argmin` |
| [F04D-L1](reps/F04D-L1_paired_bootstrap/README.md) | Paired bootstrap by group | 1 | complete | `scipy.stats.bootstrap` |
| [F06A-L1](reps/F06A-L1_TF-IDF_Weights/README.md) | Smoothed IDF from document frequency, the TF-IDF weight matrix, L2 normalization of document vectors and the ranked list for a binary query vector | 1 | complete | `sklearn.feature_extraction.text.TfidfVectorizer` with `norm=None` and `norm='l2'` |
| [F06B-L1](reps/F06B-L1_B25_Term_Frequency/README.md) | BM25: document lengths, Lucene IDF, the saturation-normalized term contribution and term-at-a-time scoring over posting lists; the IDF-variant hazard | 1 | complete | `tantivy` in-memory index, `searcher.doc_freq` and `searcher.search` hit scores |
| [F06C-L1](reps/F06C-L1_Retrieval_Metrics/README.md) | Retrieval metrics from one ranked list and graded judgments: the relevant set under a threshold, precision@k, recall@k, reciprocal rank, DCG@k, ideal DCG@k and nDCG@k, the mean over the defined values with its count; the ideal-from-the-list hazard and the unanswerable-query policy | 1 | complete | `ranx.evaluate` per query (`precision@k-l2`, `recall@k-l2`, `mrr-l2`, `ndcg@3`), `sklearn.metrics.dcg_score` and `ndcg_score` |

## Experiments

| Experiment | Finding | Verdict | Units | Status |
| --- | --- | --- | --- | --- |
| [X1](experiments/X1_fever_model_comparison/README.md) | On FEVER claim verification with the page given, a one-hidden-layer MLP did not outperform multinomial logistic regression on the same TF-IDF features: macro-F1 difference -0.028, 95% page-unit interval [-0.033, -0.022], lower on every seed. Reading the evidence added 0.013 macro-F1 over the claim text alone; every inspected failure turned on a token relation the bag-of-words input does not encode. | not established | 615 held-out Wikipedia pages (24,648 claims), 3 training seeds, 2,000 page resamples | complete |

## Layout

```
src/evalkit/              the toolkit: one mechanism per function
tests/                    one test file per toolkit module; these hold the pass checks
reps/<id>_<name>/         README.md (the rep card), rep.py, results/
experiments/<id>_<name>/  README.md (the write-up), claim.json, run.py, results/, figures/
scripts/                  dataset download at a pinned revision
data/                     ignored by git
```

## Setup

Choose the PyTorch extra that matches your hardware (`cpu` for CPU-only machines and CI, or `cu126` for CUDA 12.6 GPUs).

For CPU:

```bash
uv sync --extra cpu
uv run --extra cpu pytest
```

For CUDA 12.6:

```bash
uv sync --extra cu126
uv run --extra cu126 pytest
```
