# Logistic Regression — Explainability-Guided Phishing Email Detection

**David Nwabuche** · Master's in Applied Artificial Intelligence · IPCA, Portugal

## Overview

This research investigates whether SHAP-guided feature analysis can reduce legitimate emails incorrectly classified as phishing without increasing missed phishing emails. Logistic Regression provides the linear classification architecture, with TF-IDF representing email content and SHAP providing feature-level explanations.

Five final experimental configurations address classification errors through decision-stage refinement and targeted model training. Each is evaluated against the original locked baseline on the same 6,011-email testing partition.

**Key results**

- **41.18% fewer false positives** with feature-specific probability thresholds (17 → 10), with false negatives unchanged at 71.
- **18.18% fewer total classification errors** with targeted oversampling and sample weighting (88 → 72), achieving 98.8022% accuracy.
- **5 of 5 final configurations** reduced false positives without increasing false negatives on the evaluated dataset.

Start with [LR_08 — Comparative Experimental Summary](LR_08_Comparative_Experimental_Summary.ipynb) for the consolidated results and visualisations.

## Experimental results

### Classification outcomes

| Configuration | FP | FN | Total errors | FP reduction | FN reduction | Objective |
| --- | --- | --- | --- | --- | --- | --- |
| Locked baseline | 17 | 71 | 88 | — | — | — |
| Logit adjustment I | 16 | 70 | 86 | 5.88% | 1.41% | Yes |
| Logit adjustment II | 14 | 70 | 84 | 17.65% | 1.41% | Yes |
| Feature-specific thresholds | **10** | 71 | 81 | **41.18%** | 0.00% | Yes |
| Oversampling + weighting | 13 | **59** | **72** | 23.53% | **16.90%** | Yes |
| Targeted L2 regularisation | 12 | 71 | 83 | 29.41% | 0.00% | Yes |

### Predictive performance

| Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Locked baseline | 0.985360 | 0.992787 | 0.970552 | 0.981544 | 0.998867 |
| Logit adjustment I | 0.985693 | 0.993212 | 0.970966 | 0.981963 | 0.998869 |
| Logit adjustment II | 0.986026 | 0.994055 | 0.970966 | 0.982375 | 0.998901 |
| Feature-specific thresholds | 0.986525 | **0.995745** | 0.970552 | 0.982987 | 0.998867 |
| Oversampling + weighting | **0.988022** | 0.994503 | **0.975529** | **0.984925** | **0.998963** |
| Targeted L2 regularisation | 0.986192 | 0.994898 | 0.970552 | 0.982574 | 0.998918 |

Feature-specific thresholds achieve the highest precision and greatest false-positive reduction without retraining. Oversampling and sample weighting achieve the highest accuracy, recall, F1-score and ROC-AUC, alongside the lowest false-negative count and total classification errors.

The initial unweighted oversampling configuration is documented in LR_06; the tables above report the five final experimental configurations.

## Notebook directory

| Notebook | Purpose |
| --- | --- |
| [LR_01](LR_01_Baseline_Development_and_Evaluation.ipynb) | Dataset verification, TF-IDF extraction, baseline training, evaluation and integrity checks. |
| [LR_02](LR_02_SHAP_Feature_Analysis.ipynb) | Linear SHAP explanations across all four training classification outcomes. |
| [LR_03](LR_03_Logit_Adjustment_Experiment_I.ipynb) | Feature-specific bidirectional logit rules and eligibility assessment. |
| [LR_04](LR_04_Logit_Adjustment_Experiment_II.ipynb) | Comparative logit analysis and classification preservation criteria. |
| [LR_05](LR_05_Feature_Specific_Threshold_Experiment.ipynb) | Feature-specific probability thresholds without model retraining. |
| [LR_06](LR_06_Targeted_Oversampling_and_Sample_Weighting.ipynb) | Targeted duplication of original misclassified training emails and differential sample weighting. |
| [LR_07](LR_07_SHAP_Guided_Targeted_L2_Regularisation.ipynb) | Bidirectional feature selection and targeted L2 penalty assignment. |
| [LR_08](LR_08_Comparative_Experimental_Summary.ipynb) | Standalone comparative evaluation, visualisation and research objective verification. |

## Dataset and baseline configuration

The combined Nazario–Enron benchmark contains 20,035 emails. Labels are 0 for legitimate and 1 for phishing. The original stratified 70/30 partition is maintained throughout the comparisons.

| Email category | Training | Testing | Total |
| --- | ---: | ---: | ---: |
| Legitimate (Enron) | 8,400 | 3,600 | 12,000 |
| Phishing (Nazario) | 5,624 | 2,411 | 8,035 |
| **Total** | **14,024** | **6,011** | **20,035** |

| Baseline parameter | Configuration |
| --- | --- |
| Feature representation | TF-IDF, word unigrams and bigrams |
| Vocabulary size | 50,000 |
| Classifier | scikit-learn Logistic Regression |
| Optimisation solver | `lbfgs` |
| Regularisation | L2, `C=1.0` |
| Maximum iterations | 1,000 |
| Classification threshold | 0.50 |
| Random seed | 42 |

The baseline vectoriser is fitted exclusively on the training partition. The original model and its artifact fingerprints provide a fixed experimental reference. The oversampling experiment separately refits a one- to five-word n-gram vectoriser on its augmented training corpus.

## Explainability-guided methodology

1. Establish and preserve the original baseline model and predictions.
2. Compute linear SHAP explanations using the training background and verify logit reconstruction.
3. Compare feature contributions associated with correct and incorrect classifications, accounting for contribution direction, feature presence and classification context.
4. Construct targeted logit adjustments, probability thresholds, training interventions or feature-specific penalties.
5. Evaluate each final configuration against the locked baseline using the original testing partition and both classification-error conditions.

For the linear model, the interventional SHAP contribution of feature j is its learned coefficient multiplied by the difference between the email's TF-IDF value and that feature's mean TF-IDF value in the background distribution. Positive and negative contributions indicate movement towards phishing and legitimate classification, respectively.

## Reproducing the experiments

**Quick start — results only:** Open LR_08 and run its five code cells in order. It reproduces the comparison tables and visualisation from recorded evaluation results without original email texts or fitted models. It requires Python, pandas, NumPy, Matplotlib and IPython.

**Full experimental workflow:**

1. Obtain the original prepared dataset using an authorised source and preserve its original record order, labels and fingerprints.
2. Run LR_01 to restore or develop the baseline and create the model, fitted vectoriser, configuration and SHA-256 integrity manifest.
3. Run LR_02 for explainability analysis, followed by LR_03–LR_07 in their documented stage order. Each experiment compares against the original baseline rather than chaining improvements from other experiments.
4. Review LR_08 for the consolidated final comparison.

The archived implementation is designed for its original notebook environment and artifact layout. Full execution requires adapting the storage paths and supplying the expected input artifacts. LR_06 additionally requires the approved FP and FN oversampling source CSVs (`LR6_4_Approved_FP_Oversampling_88.csv` and `LR6_4_Approved_FN_Oversampling_88.csv`, or the verified original upload equivalents). The repository baseline configuration record is `LR_Baseline_Configuration.json`; the archived runtime expects the generated configuration named `LR1_6_0_Baseline_Configuration.json`. Preserve the original runtime artifact filenames when executing the notebooks. A configuration JSON alone is not a substitute for the trained model, vectoriser or integrity manifest.

The recorded baseline environment used Python 3.13.18 on CPU, scikit-learn 1.6.1, SHAP 0.50.0, NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, Matplotlib 3.10.3, seaborn 0.13.2 and joblib 1.5.1. GPU acceleration is not required for this model.

## Evaluation interpretation

The primary success criterion is FP < 17 and FN ≤ 71. False positives are legitimate emails incorrectly classified as phishing; false negatives are phishing emails incorrectly classified as legitimate. The archived confusion matrices use the project's TP/TN naming convention, whereas precision, recall and F1-score treat phishing as the positive class.

The reported findings are comparative experimental evidence on the evaluated dataset, not an external validation of generalisation. Aggregate reductions do not necessarily preserve every individual correct prediction. The two email classes originate from different corpora, so corpus-specific associations should also be considered when extending the approach to other datasets. SHAP explains the learned prediction behaviour; it does not independently establish a causal effect of a word on classification errors.

## Research contribution

This investigation demonstrates how explainability can guide practical refinement at both the model learning and classification decision stages. The comparison provides empirical evidence for targeted improvements that reduce false positives while preserving or improving aggregate phishing detection performance.
