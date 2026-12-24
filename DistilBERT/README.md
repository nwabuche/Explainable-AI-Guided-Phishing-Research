# DistilBERT — Explainability-Guided Phishing Email Detection
# DistilBERT — Explainability-Guided Phishing Email Detection

**David Nwabuche** · Master's in Applied Artificial Intelligence · IPCA, Portugal

## Overview

This research investigates whether SHAP-guided feature analysis can reduce legitimate emails incorrectly classified as phishing without increasing missed phishing emails. DistilBERT provides the contextual deep learning architecture, using transformer-based language representations to classify legitimate and phishing emails.

Four successful principal experimental configurations address classification errors through targeted regularisation, context-aware supervision, synthetic email augmentation and differential sample weighting. Each is compared with the original locked baseline on the same 6,011-email testing partition.

**Key results**

- **33.33% fewer false positives** with context-aware supervision (18 → 12).
- **28.57% fewer false negatives** with synthetic email sample weighting (21 → 15).
- **28.21% fewer total classification errors** with sample weighting (39 → 28), achieving 99.5342% accuracy.
- **4 successful principal configurations** satisfy both classification error conditions on the evaluated dataset.

Start with [DB_07 — Comparative Experimental Summary](DB_07_Comparative_Experimental_Summary.ipynb) for the consolidated results and visualisations.

## Experimental results

### Classification outcomes

| Configuration | FP | FN | Total errors | FP reduction | FN reduction | Objective |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Locked baseline | 18 | 21 | 39 | — | — | — |
| SHAP-guided regularisation | 16 | 21 | 37 | 11.11% | 0.00% | Yes |
| Context-aware supervision | **12** | 19 | 31 | **33.33%** | 9.52% | Yes |
| Synthetic email augmentation | 17 | 18 | 35 | 5.56% | 14.29% | Yes |
| Synthetic email sample weighting | 13 | **15** | **28** | 27.78% | **28.57%** | Yes |

### Predictive performance

| Configuration | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Locked baseline | 0.993512 | 0.992525 | 0.991290 | 0.991907 | 0.999806 |
| SHAP-guided regularisation | 0.993845 | 0.993350 | 0.991290 | 0.992319 | 0.999813 |
| Context-aware supervision | 0.994843 | **0.995008** | 0.992119 | 0.993562 | **0.999866** |
| Synthetic email augmentation | 0.994177 | 0.992946 | 0.992534 | 0.992740 | 0.999779 |
| Synthetic email sample weighting | **0.995342** | 0.994604 | **0.993779** | **0.994191** | 0.999797 |

Context-aware supervision achieves the highest precision, ROC-AUC and false-positive reduction among the principal configurations. Synthetic email sample weighting achieves the highest accuracy, recall and F1-score, alongside the lowest false-negative count and total classification errors.

The portfolio presents the principal successful configurations. An additional successful contextual evaluation is documented in DB_04 without replacing the main Run_01 comparison.

## Notebook directory

| Notebook | Purpose |
| --- | --- |
| [DB_01](DB_01_Baseline_Development_and_Evaluation.ipynb) | Tokenisation, baseline fine-tuning, classification evaluation and integrity verification. |
| [DB_02](DB_02_SHAP_Feature_Analysis.ipynb) | Partition SHAP token contributions across the four classification outcome groups. |
| [DB_03](DB_03_SHAP_Guided_Regularisation.ipynb) | Feature-specific targeted loss regularisation and classification weighting. |
| [DB_04](DB_04_SHAP_Guided_Contextual_Supervision.ipynb) | Contextual evidence selection and context-aware supervised fine-tuning. |
| [DB_05](DB_05_SHAP_Guided_Synthetic_Email_Augmentation.ipynb) | Training-based SHAP feature selection, bidirectional synthetic augmentation and evaluation. |
| [DB_06](DB_06_SHAP_Guided_Sample_Weighting.ipynb) | Differential sample weighting, weighted cross-entropy training and comparative evaluation. |
| [DB_07](DB_07_Comparative_Experimental_Summary.ipynb) | Consolidated results, metric verification, comparative visualisation and research objective assessment. |

### Supporting resources

| Resource | Purpose |
| --- | --- |
| [Baseline configuration](DB_Baseline_Configuration.json) | Original training parameters, baseline performance and integrity information. |
| [Comparative inference demonstration](../Inference_Demonstration.ipynb) | Supervised learning, feature representation, inference and evaluation across all three model architectures. |
| [Shared dependencies](../requirements.txt) | Python packages required for the experimental workflows. |
| [Dataset documentation](../DATASET.md) | Dataset composition, classification labels, partitioning and data access guidance. |

## Dataset and baseline configuration

The combined Nazario–Enron benchmark contains 20,035 emails. Labels are 0 for legitimate and 1 for phishing. The original stratified 70/30 partition is maintained throughout the comparisons.

| Email category | Training | Testing | Total |
| --- | ---: | ---: | ---: |
| Legitimate (Enron) | 8,400 | 3,600 | 12,000 |
| Phishing (Nazario) | 5,624 | 2,411 | 8,035 |
| **Total** | **14,024** | **6,011** | **20,035** |

| Baseline parameter | Configuration |
| --- | --- |
| Pretrained checkpoint | `distilbert-base-uncased` |
| Architecture | Transformer-based sequence classification |
| Input representation | Token IDs and attention masks |
| Maximum sequence length | 256 tokens |
| Output classes | 2 |
| Training epochs | 2 |
| Training batch size per device | 8 |
| Learning rate | 0.00002 |
| Weight decay | 0.01 |
| Padding | Dynamic |
| Mixed precision | Enabled when CUDA is available |
| Classification threshold | 0.50 |
| Random seed | 42 |

The pretrained model is fine-tuned using the original training partition. Emails exceeding the maximum token length are truncated. Softmax transforms the model output logits into class probabilities, and the original baseline selects the class with the highest logit.

## Explainability-guided methodology

1. Establish and preserve the original DistilBERT baseline and testing predictions.
2. Compute Partition SHAP explanations and verify the numerical consistency of token contributions.
3. Examine feature contributions across correctly and incorrectly classified emails, considering contribution direction and contextual relationships.
4. Develop targeted interventions through loss regularisation, contextual supervision, synthetic training data augmentation and sample weighting.
5. Evaluate the principal configurations against the original locked baseline using both classification error conditions.

The SHAP analysis examines 79 emails: 20 correctly classified legitimate emails, all 18 false positives, all 21 false negatives and 20 correctly classified phishing emails. Token-ID-aligned explanations support the identification and interpretation of influential features within the retained model input.

### Principal refinement approaches

| Approach | Intervention |
| --- | --- |
| Targeted regularisation | Select 14 SHAP features and introduce a targeted loss term with strength 0.10. |
| Context-aware supervision | Use selected training excerpts with their original labels alongside full-email training. |
| Synthetic email augmentation | Add 88 legitimate and 88 phishing synthetic records to the original training dataset. |
| Synthetic sample weighting | Retain the same 176 synthetic records and assign differentiated sample weights. |

### Sample-weighted training configuration

| Training group | Records | Weight per email | Effective weight |
| --- | ---: | ---: | ---: |
| Original emails | 14,024 | 1.00 | 14,024.00 |
| Synthetic legitimate | 88 | 1.10 | 96.80 |
| Synthetic phishing | 88 | 2.00 | 176.00 |
| **Total** | **14,200** | — | **14,296.80** |

The weighted model independently fine-tunes the pretrained checkpoint using per-sample weighted cross-entropy averaged over each mini-batch. Original email weights remain unchanged.

## Reproducing the experiments

**Quick start — results only:** Open [DB_07](DB_07_Comparative_Experimental_Summary.ipynb) and run its five code cells in order. The notebook reproduces comparative tables, numerical consistency checks and visualisations from the recorded results without loading or retraining the models.

**Full experimental workflow:**

1. Obtain authorised copies of the original prepared dataset and preserve the original partition fingerprints.
2. Use DB_01 to develop the baseline or restore its preserved model, tokenizer and evaluation artefacts.
3. Follow DB_02 for the recorded SHAP analysis and the relevant explanation verification procedures.
4. Follow DB_03–DB_06 for the targeted refinement approaches, supplying each notebook's required verified inputs.
5. Preserve new model outputs in separate directories and evaluate against the original locked baseline.

A compatible Python environment with PyTorch, Transformers, SHAP and the supporting numerical and visualisation libraries is required. CUDA is required for the optional fine-tuning procedures that specify GPU execution. Use the original recorded environment versions when exact restoration is required.

The notebooks retain the original implemented methods and recorded evaluation evidence. Optional training and evaluation require private authorised inputs, including the original email partitions, SHAP explanation records, contextual evidence, synthetic collections and model checkpoints. These are not distributed in the public repository. Local execution paths and optional execution switches are documented in the relevant notebooks.

## Evaluation interpretation

The primary success criterion is FP < 18 and FN ≤ 21. False positives are legitimate emails incorrectly classified as phishing; false negatives are phishing emails incorrectly classified as legitimate. The research-specific confusion matrix convention is retained, whereas precision, recall and F1-score treat phishing as the positive class.

The baseline explanation analysis examines the original testing classification groups. The subsequent training-based contextual and synthetic augmentation procedures use the original training evidence as documented in the corresponding notebooks. Actual testing labels are used for calculating evaluation metrics, not as model input features.

The reported findings demonstrate comparative performance on the evaluated dataset; independent external generalisation requires further evaluation. Corpus-specific associations and input truncation should be considered when extending the methodology to other email sources.

## Research contribution

This investigation demonstrates that explainability-guided refinement can improve an already highly accurate contextual language classifier. SHAP-derived feature evidence supports targeted learning interventions, improving legitimate email classification while preserving or improving aggregate phishing detection performance.
