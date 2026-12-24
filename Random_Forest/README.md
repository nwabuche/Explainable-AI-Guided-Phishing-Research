

# Random Forest — Explainability-Guided Phishing Email Detection

**David Nwabuche** · Master's in Applied Artificial Intelligence · IPCA, Portugal

## Overview

This research investigates whether SHAP-guided feature analysis can reduce legitimate emails incorrectly classified as phishing without increasing missed phishing emails. Random Forest provides the non-linear ensemble classification architecture, implemented using XGBoost parallel decision trees with TF-IDF text representation and exact Tree SHAP explanations.

Seven successful experimental configurations are presented across five refinement approaches. Each configuration is compared with the original locked baseline on the same 6,011-email testing partition.

**Key results**

- **20.31% fewer false positives** with feature-specific probability thresholds (64 → 51), with false negatives unchanged at 191.
- **13.33% fewer total classification errors** with SHAP-guided feature weighting and reduced L2 regularisation (255 → 221), achieving 96.3234% accuracy.
- **15.18% fewer false negatives** with initial bidirectional synthetic email augmentation (191 → 162), while also reducing false positives.
- **7 successful configurations** satisfy both classification error conditions on the evaluated dataset.

## Experimental results

### Classification outcomes

| Configuration | FP | FN | Total errors | FP reduction | FN reduction | Objective |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Locked baseline | 64 | 191 | 255 | — | — | — |
| L2 regularisation (λ = 0.5) | 54 | 167 | **221** | 15.63% | 12.57% | Yes |
| L2 regularisation (λ = 2.0) | 56 | 176 | 232 | 12.50% | 7.85% | Yes |
| Synthetic legitimate augmentation | 55 | 167 | 222 | 14.06% | 12.57% | Yes |
| Initial bidirectional augmentation | 60 | **162** | 222 | 6.25% | **15.18%** | Yes |
| Expanded bidirectional augmentation + weighting | 55 | 187 | 242 | 14.06% | 2.09% | Yes |
| Counterfactual augmentation | 63 | 187 | 250 | 1.56% | 2.09% | Yes |
| Feature-specific thresholds | **51** | 191 | 242 | **20.31%** | 0.00% | Yes |

The exact false-positive reduction for L2 regularisation at λ = 0.5 is 15.625%; the table rounds it to 15.63%.

### Predictive performance

| Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Locked baseline | 0.957578 | 0.971979 | 0.920780 | 0.945687 | 0.993053 |
| L2 regularisation (λ = 0.5) | **0.963234** | 0.976501 | 0.930734 | **0.953069** | **0.993931** |
| L2 regularisation (λ = 2.0) | 0.961404 | 0.975557 | 0.927001 | 0.950659 | 0.993622 |
| Synthetic legitimate augmentation | 0.963068 | 0.976077 | 0.930734 | 0.952866 | 0.993674 |
| Initial bidirectional augmentation | 0.963068 | 0.974015 | **0.932808** | 0.952966 | 0.993520 |
| Expanded bidirectional augmentation + weighting | 0.959740 | 0.975867 | 0.922439 | 0.948401 | 0.992669 |
| Counterfactual augmentation | 0.958410 | 0.972453 | 0.922439 | 0.946786 | 0.992955 |
| Feature-specific thresholds | 0.959740 | **0.977543** | 0.920780 | 0.948313 | 0.993053 |

Feature-specific thresholds achieve the greatest false-positive reduction and highest precision without retraining or changing the original probability scores. The reduced L2 configuration achieves the highest accuracy, F1-score and ROC-AUC, alongside the lowest total classification errors. Initial bidirectional augmentation achieves the highest recall and lowest false-negative count.

The original research also investigated feature attenuation, ablation and contextual supervision. This portfolio focuses on configurations that satisfied the primary research objective rather than presenting unsuccessful configurations as successful results.

## Notebook directory

| Notebook | Purpose |
| --- | --- |
| [RF_01](RF_01_Baseline_Development_and_Evaluation.ipynb) | Dataset verification, TF-IDF extraction, GPU Random Forest training, baseline evaluation and integrity checks. |
| [RF_02](RF_02_SHAP_Feature_Analysis.ipynb) | Exact Tree SHAP explanations across all four classification outcome groups. |
| [RF_03](RF_03_SHAP_Guided_L2_Regularisation.ipynb) | Feature selection weighting and comparative reduced and increased L2 regularisation. |
| [RF_04](RF_04_Synthetic_Legitimate_Email_Augmentation.ipynb) | Contextual evidence, 108 synthetic legitimate emails and augmented Random Forest evaluation. |
| [RF_05](RF_05_Bidirectional_Synthetic_Email_Augmentation.ipynb) | Initial and expanded bidirectional augmentation, extended n-gram representation and class-specific weighting. |
| [RF_06](RF_06_SHAP_Guided_Counterfactual_Augmentation.ipynb) | Directional feature analysis, controlled contextual modification and provisional counterfactual training augmentation. |
| [RF_07](RF_07_Feature_Specific_Threshold_Optimisation.ipynb) | Feature-specific SHAP and probability thresholds, robustness, safety margins, classification preservation and ROC operating-point evaluation. |

## Dataset and baseline configuration

The combined Nazario–Enron benchmark contains 20,035 emails. Labels are 0 for legitimate and 1 for phishing. The original stratified 70/30 partition is maintained throughout the comparisons.

| Email category | Training | Testing | Total |
| --- | ---: | ---: | ---: |
| Legitimate (Enron) | 8,400 | 3,600 | 12,000 |
| Phishing (Nazario) | 5,624 | 2,411 | 8,035 |
| **Total** | **14,024** | **6,011** | **20,035** |

| Baseline parameter | Configuration |
| --- | --- |
| Feature representation | TF-IDF, word unigrams |
| Vocabulary size | 20,000 |
| Classifier | XGBoost Random Forest |
| Objective | Binary logistic classification |
| Parallel decision trees | 100 |
| Maximum tree depth | 10 |
| Boosting rounds | 1 |
| Learning rate | 1.00 |
| Row subsampling | 0.80 |
| Column subsampling per node | 0.80 |
| L2 regularisation | 1.00 |
| L1 regularisation | 0.00 |
| Training device | CUDA-enabled GPU |
| Classification threshold | 0.50 |
| Random seed | 42 |

The baseline vectoriser is fitted exclusively on the training partition. The original trained model, vectoriser, feature ordering and dataset fingerprints establish a fixed experimental reference. The expanded bidirectional augmentation configuration separately fits a one- to five-word n-gram vectoriser while maintaining the 20,000-feature vocabulary size.

## Explainability-guided methodology

1. Establish and preserve the original baseline model and predictions.
2. Compute exact Tree SHAP contributions and verify probability reconstruction from the raw model output.
3. Examine feature contributions across correct and incorrect classification outcomes, considering feature presence, contribution direction and contextual relationships.
4. Develop targeted feature selection weights, regularisation configurations, synthetic or counterfactual training examples, or feature-specific probability thresholds.
5. Evaluate each successful configuration against the locked baseline using the original testing partition and both classification-error conditions.

For the tree ensemble, the raw prediction margin is the sum of the expected-value term and individual Tree SHAP contributions. The sigmoid function converts this margin to the estimated phishing probability. Positive contributions support phishing classification, while negative contributions support legitimate classification. The influence of an individual feature can vary with its value and the learned tree paths.

The probability threshold intervention requires both the presence of a selected feature and a sufficient positive SHAP contribution. An existing phishing prediction is reclassified as legitimate only when its original probability also falls below the corresponding feature-specific threshold.

## Reproducing the experiments

**Quick start — results only:** Open the notebook links above to inspect the recorded outputs, comparative tables and original figures without downloading the private datasets or retraining the models.

**Full experimental workflow:**

1. Obtain the original prepared dataset using an authorised source and preserve its record order, labels and fingerprints.
2. Run RF_01 to establish or restore the original model, fitted vectoriser, feature ordering, data partitions and SHA-256 integrity records.
3. Run RF_02 for the baseline explainability analysis. Follow RF_03–RF_07 in their documented stage order, using the original locked baseline as the common reference.
4. Supply the verified archived inputs required by each intervention and preserve the resulting model and configuration records.

The archived implementation is designed for its original notebook environment and artefact layout. Full execution requires adapting the storage paths and supplying the expected input artefacts. Relevant dependencies include Python, XGBoost, scikit-learn, NumPy, pandas, SciPy, joblib, Matplotlib, seaborn and IPython. The baseline uses CUDA-enabled training, and the original code documents its environment and version checks.

RF_03 and RF_04 require the original SHAP feature ranking and contextual evidence as documented in their notebooks. RF_04 and RF_05 additionally require the original synthetic email collections and relevant integrity manifests. RF_06 requires the original counterfactual candidate and evaluation records for model recovery, while RF_07 requires the archived initial and refined threshold records.

The repository preserves the implementation and recorded numerical evidence without embedding original email texts, private synthetic collections or trained models. A baseline configuration record is not a substitute for the original model, vectoriser, data partitions or integrity manifest.

## Evaluation interpretation

The primary success criterion is FP < 64 and FN ≤ 191. False positives are legitimate emails incorrectly classified as phishing; false negatives are phishing emails incorrectly classified as legitimate. The archived confusion matrices use the research-specific TP/TN naming convention, whereas precision, recall and F1-score treat phishing as the positive class.

The baseline explanation analysis examines the original testing classification groups. Subsequent interventions use the feature evidence and original training context documented in their respective notebooks. The feature-specific threshold rules are determined and assessed using the original training dataset before final testing.

The reported findings constitute comparative evidence on the evaluated dataset rather than external validation of generalisation. Aggregate reductions do not necessarily preserve every individual correct prediction. The email categories originate from different corpora, so corpus-specific associations should be considered when extending the methodology. Counterfactual examples were computationally screened, but independent semantic validation remained pending.

## Research contribution

This investigation demonstrates how Tree SHAP explanations can guide targeted refinement of a non-linear ensemble classifier at both the model learning and classification decision stages. The findings provide empirical evidence for improvements in legitimate email classification while preserving or improving aggregate phishing detection performance.
