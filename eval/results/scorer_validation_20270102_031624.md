# Scorer agreement with human labels

Command: `python eval/validate_scorers.py --save-config`

Correctness NLI model: cross-encoder/nli-deberta-v3-small. Grounding model: lytang/MiniCheck-RoBERTa-Large.
Each dataset contributes 100 calibration and 100 held-out items, half positive and half negative, so chance accuracy is 0.5.

## Correctness

Chosen on calibration: **nli_recall_mix** >= 0.225

| Held-out set | Scorer | Calib. AUROC | AUROC | Accuracy | Cohen's kappa |
|---|---|---|---|---|---|
| EVOUNA-NQ | token_recall | 0.830 | 0.961 | 0.890 [0.81, 0.94] | 0.780 [0.65, 0.90] |
| EVOUNA-NQ | token_f1 | 0.822 | 0.941 | 0.790 [0.70, 0.86] | 0.580 [0.42, 0.72] |
| EVOUNA-NQ | nli | 0.894 | 0.827 | 0.750 [0.66, 0.82] | 0.500 [0.34, 0.66] |
| EVOUNA-NQ | nli_recall_mix | 0.933 | 0.962 | 0.880 [0.80, 0.93] | 0.760 [0.63, 0.88] |
| MOCHA | token_recall | 0.830 | 0.788 | 0.730 [0.64, 0.81] | 0.460 [0.28, 0.62] |
| MOCHA | token_f1 | 0.822 | 0.836 | 0.760 [0.67, 0.83] | 0.520 [0.36, 0.68] |
| MOCHA | nli | 0.894 | 0.923 | 0.860 [0.78, 0.91] | 0.720 [0.58, 0.84] |
| MOCHA | nli_recall_mix | 0.933 | 0.903 | 0.830 [0.74, 0.89] | 0.660 [0.51, 0.80] |

## Grounding

Chosen on calibration: **minicheck_min** >= 0.068

| Held-out set | Scorer | Calib. AUROC | AUROC | Accuracy | Cohen's kappa |
|---|---|---|---|---|---|
| RAGTruth-QA | minicheck_min | 0.859 | 0.868 | 0.790 [0.70, 0.86] | 0.580 [0.42, 0.74] |
| RAGTruth-QA | minicheck_mean | 0.759 | 0.800 | 0.740 [0.65, 0.82] | 0.480 [0.30, 0.64] |
