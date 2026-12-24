# Explainability-Guided Feature Analysis for Reducing False Positives in Phishing Email Detection Without Increasing False Negatives

**David Nwabuche**  
Master's in Applied Artificial Intelligence · IPCA, Portugal  
Supervisor: Prof. Sandro Carvalho

## Project overview

This research investigates how explainable artificial intelligence (XAI) can improve phishing email detection by identifying the textual features associated with classification errors and translating those explanations into targeted model refinements.

The central objective is to **reduce the number of legitimate emails incorrectly classified as phishing without increasing the number of phishing emails missed by the classifier**.

Three models are investigated independently: Logistic Regression, Random Forest and DistilBERT. They represent linear machine learning, non-linear ensemble learning and transformer-based deep learning, respectively. SHAP (SHapley Additive exPlanations) provides the explanatory evidence used to guide the interventions.

The repository presents the original baselines, feature analysis, successful refinement configurations, recorded evaluation results and reproducibility information.

## Results at a glance

All three model architectures achieved the research objective on the original 6,011-email testing dataset.

| Model | Baseline FP | Lowest FP | FP reduction | FN at lowest FP | Baseline FN |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 17 | **10** | **41.18%** | 71 | 71 |
| Random Forest | 64 | **51** | **20.31%** | 191 | 191 |
| DistilBERT | 18 | **12** | **33.33%** | 19 | 21 |

The lowest false-positive counts were achieved by feature-specific probability thresholds for Logistic Regression and Random Forest, and context-aware supervision for DistilBERT.

The following configurations achieved the greatest reduction in **total classification errors** within their respective model families.

| Model | Best total-error configuration | Baseline errors | Final errors | Error reduction | Final accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Logistic Regression | Targeted oversampling + sample weighting | 88 | 72 | 18.18% | 98.80% |
| Random Forest | Feature weighting + L2 regularisation (λ = 0.5) | 255 | 221 | 13.33% | 96.32% |
| DistilBERT | Synthetic email sample weighting | 39 | 28 | **28.21%** | **99.53%** |

The best configuration for reducing false positives is therefore not necessarily the configuration with the fewest total errors. Both outcomes are reported separately.

## Repository navigation

| Research component | Documentation | Comparative evaluation |
| :--- | :--- | :--- |
| Logistic Regression | [Model README](Logistic_Regression/README.md) | [LR experimental summary](Logistic_Regression/LR_08_Comparative_Experimental_Summary.ipynb) |
| Random Forest | [Model README](Random_Forest/README.md) | [RF experimental summary](Random_Forest/RF_08_Comparative_Experimental_Summary.ipynb) |
| DistilBERT | [Model README](DistilBERT/README.md) | [DB experimental summary](DistilBERT/DB_07_Comparative_Experimental_Summary.ipynb) |
| Supervised learning and inference | [Shared inference demonstration](Inference_Demonstration.ipynb) | Original baseline predictions and evaluation workflow |
| Dataset | [Dataset documentation](DATASET.md) | Sources, preparation, class distribution and integrity |

Each model has its own detailed README, ordered notebooks and baseline configuration JSON. This main README provides the cross-model overview.

## Dataset and experimental design

The research uses a combined Nazario–Enron corpus of 20,035 emails.

| Email category | Source | Label | Training | Testing | Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Legitimate | Enron | 0 | 8,400 | 3,600 | 12,000 |
| Phishing | Nazario | 1 | 5,624 | 2,411 | 8,035 |
| **Total** | | | **14,024** | **6,011** | **20,035** |

- Stratified 70/30 training and testing partition, with random seed 42.
- Original dataset and classification labels preserved as the experimental reference.
- Dataset and saved baseline artefact integrity checked using SHA-256 fingerprints.
- Each intervention evaluated against its own original locked model baseline using the same original testing partition.

### Evaluation criteria

A configuration satisfies the research objective when both conditions hold:

- Adjusted false positives < baseline false positives.
- Adjusted false negatives ≤ baseline false negatives.

Accuracy, precision, recall, F1-score and ROC-AUC provide complementary measures of predictive performance.

**Classification convention:** The research uses TP for correctly classified legitimate emails and TN for correctly classified phishing emails. FP denotes legitimate emails classified as phishing, and FN denotes phishing emails classified as legitimate. Precision, recall, F1-score and ROC-AUC are calculated with phishing (label 1) as the positive class. This distinction is maintained throughout the comparisons.

## Explainability-guided methodology

1. **Establish the baseline:** prepare numerical inputs, train the original classifier, evaluate its predictions and preserve the model configuration.
2. **Explain classification outcomes:** use SHAP to examine influential features associated with both correct and incorrect classifications.
3. **Analyse contextual evidence:** compare feature contributions, occurrence patterns and behaviour across legitimate and phishing emails.
4. **Design targeted interventions:** modify classification decisions, feature influence, training examples or sample weights according to the model architecture.
5. **Evaluate classification performance:** compare the intervention with its locked baseline, examining false positives and false negatives independently.
6. **Preserve experimental evidence:** document configurations, numerical outcomes and integrity checks.

| Model | Original input representation | Explainability method |
| :--- | :--- | :--- |
| Logistic Regression | 50,000 TF-IDF word unigram and bigram features | Interventional linear SHAP |
| Random Forest | 20,000 TF-IDF word unigram features | Exact Tree SHAP |
| DistilBERT | Contextual token representations, maximum 256 tokens | Token-level Partition SHAP |

## 1. Logistic Regression

The scikit-learn Logistic Regression baseline learns coefficients over a sparse TF-IDF representation. The investigations address both training-stage refinement and post-training classification decisions.

**Baseline configuration:** L2 regularisation, C = 1.0, L-BFGS solver and classification threshold 0.50.

### Experimental outcomes and implementation

| Configuration / notebook | FP | FN | Total errors |
| :--- | ---: | ---: | ---: |
| [LR_01 — Original baseline](Logistic_Regression/LR_01_Baseline_Development_and_Evaluation.ipynb) | 17 | 71 | 88 |
| [LR_03 — Bidirectional logit adjustment I](Logistic_Regression/LR_03_Logit_Adjustment_Experiment_I.ipynb) | 16 | 70 | 86 |
| [LR_04 — Comparative logit adjustment II](Logistic_Regression/LR_04_Logit_Adjustment_Experiment_II.ipynb) | 14 | 70 | 84 |
| [LR_05 — Feature-specific probability thresholds](Logistic_Regression/LR_05_Feature_Specific_Threshold_Experiment.ipynb) | **10** | 71 | 81 |
| [LR_06 — Targeted oversampling and sample weighting](Logistic_Regression/LR_06_Targeted_Oversampling_and_Sample_Weighting.ipynb) | 13 | **59** | **72** |
| [LR_07 — Targeted L2 regularisation](Logistic_Regression/LR_07_SHAP_Guided_Targeted_L2_Regularisation.ipynb) | 12 | 71 | 83 |

**Additional resources:** [LR_02 — SHAP feature analysis](Logistic_Regression/LR_02_SHAP_Feature_Analysis.ipynb) · [LR_08 — Comparative experimental summary](Logistic_Regression/LR_08_Comparative_Experimental_Summary.ipynb) · [Baseline configuration](Logistic_Regression/LR_Baseline_Configuration.json)

**Technical contribution:** Feature-specific logit and probability threshold rules refine classification decisions without retraining the baseline. Oversampling and weighting strengthen relevant training examples, while feature-specific L2 regularisation modifies the effective penalty on selected coefficients.

All five reported refinement configurations reduced false positives without increasing false negatives. The probability threshold approach reduced false positives by 41.18%, while weighted targeted oversampling reduced total errors from 88 to 72.

## 2. Random Forest

The ensemble baseline is implemented using XGBoost's Random Forest functionality, with 100 parallel decision trees constructed within one boosting round and a maximum tree depth of 10. Exact Tree SHAP explains feature contributions along the learned tree paths.

### Experimental outcomes and implementation

| Configuration / notebook | FP | FN | Total errors |
| :--- | ---: | ---: | ---: |
| [RF_01 — Original baseline](Random_Forest/RF_01_Baseline_Development_and_Evaluation.ipynb) | 64 | 191 | 255 |
| [RF_03 — L2 regularisation (λ = 0.5)](Random_Forest/RF_03_SHAP_Guided_L2_Regularisation.ipynb) | 54 | 167 | **221** |
| [RF_03 — L2 regularisation (λ = 2.0)](Random_Forest/RF_03_SHAP_Guided_L2_Regularisation.ipynb) | 56 | 176 | 232 |
| [RF_04 — Synthetic legitimate augmentation](Random_Forest/RF_04_Synthetic_Legitimate_Email_Augmentation.ipynb) | 55 | 167 | 222 |
| [RF_05 — Initial bidirectional augmentation](Random_Forest/RF_05_Bidirectional_Synthetic_Email_Augmentation.ipynb) | 60 | **162** | 222 |
| [RF_05 — Expanded bidirectional augmentation and weighting](Random_Forest/RF_05_Bidirectional_Synthetic_Email_Augmentation.ipynb) | 55 | 187 | 242 |
| [RF_06 — Counterfactual training augmentation](Random_Forest/RF_06_SHAP_Guided_Counterfactual_Augmentation.ipynb) | 63 | 187 | 250 |
| [RF_07 — Feature-specific probability thresholds](Random_Forest/RF_07_Feature_Specific_Threshold_Optimisation.ipynb) | **51** | 191 | 242 |

**Additional resources:** [RF_02 — SHAP feature analysis](Random_Forest/RF_02_SHAP_Feature_Analysis.ipynb) · [RF_08 — Comparative experimental summary](Random_Forest/RF_08_Comparative_Experimental_Summary.ipynb) · [Baseline configuration](Random_Forest/RF_Baseline_Configuration.json)

**Technical contribution:** SHAP-guided feature-selection weights and regularisation control tree learning, while contextual synthetic examples and screened counterfactual training records provide additional labelled evidence. Feature-specific decision rules combine feature presence, SHAP contribution and phishing probability to refine predictions without retraining.

The seven reported successful configurations demonstrate that suitable interventions can reduce classification errors while preserving phishing detection. The threshold method reduced false positives by 20.31%, and the reduced L2 configuration achieved the lowest total error count.

## 3. DistilBERT

The transformer-based model fine-tunes the pretrained `distilbert-base-uncased` checkpoint for binary email classification. The original baseline uses a maximum sequence length of 256 tokens, two training epochs and a learning rate of 0.00002.

### Experimental outcomes and implementation

| Configuration / notebook | FP | FN | Total errors |
| :--- | ---: | ---: | ---: |
| [DB_01 — Original baseline](DistilBERT/DB_01_Baseline_Development_and_Evaluation.ipynb) | 18 | 21 | 39 |
| [DB_03 — SHAP-guided regularisation](DistilBERT/DB_03_SHAP_Guided_Regularisation.ipynb) | 16 | 21 | 37 |
| [DB_04 — Context-aware supervision](DistilBERT/DB_04_SHAP_Guided_Contextual_Supervision.ipynb) | **12** | 19 | 31 |
| [DB_05 — Synthetic email augmentation](DistilBERT/DB_05_SHAP_Guided_Synthetic_Email_Augmentation.ipynb) | 17 | 18 | 35 |
| [DB_06 — Synthetic email sample weighting](DistilBERT/DB_06_SHAP_Guided_Sample_Weighting.ipynb) | 13 | **15** | **28** |

**Additional resources:** [DB_02 — SHAP feature analysis](DistilBERT/DB_02_SHAP_Feature_Analysis.ipynb) · [DB_07 — Comparative experimental summary](DistilBERT/DB_07_Comparative_Experimental_Summary.ipynb) · [Baseline configuration](DistilBERT/DB_Baseline_Configuration.json) · [Dependencies](DistilBERT/requirements.txt)

**Technical contribution:** Token-level explanations guide contextual supervision, targeted loss regularisation and bidirectional synthetic augmentation. The final weighted configuration retains the 14,024 original training emails at weight 1.00, alongside 88 synthetic legitimate emails at weight 1.10 and 88 synthetic phishing emails at weight 2.00.

Context-aware supervision reduced false positives by 33.33%. Synthetic sample weighting reduced total errors by 28.21%, increasing accuracy from 99.35% to 99.53% while reducing both error categories.

## Cross-model predictive performance

The table compares each original baseline with the configuration achieving the fewest total classification errors within its model family. Metrics are shown on a 0–1 scale.

| Model / configuration | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression — baseline | 0.985360 | 0.992787 | 0.970552 | 0.981544 | 0.998867 |
| Logistic Regression — weighted oversampling | **0.988022** | 0.994503 | 0.975529 | 0.984925 | 0.998963 |
| Random Forest — baseline | 0.957578 | 0.971979 | 0.920780 | 0.945687 | 0.993053 |
| Random Forest — L2 = 0.5 | **0.963234** | 0.976501 | 0.930734 | 0.953069 | 0.993931 |
| DistilBERT — baseline | 0.993512 | 0.992525 | 0.991290 | 0.991907 | 0.999806 |
| DistilBERT — synthetic sample weighting | **0.995342** | 0.994604 | 0.993779 | 0.994191 | 0.999797 |

DistilBERT achieved the highest accuracy and lowest total classification errors on this benchmark. Logistic Regression achieved the largest relative reduction in false positives. The feature-specific probability threshold experiments also show that classification errors can be reduced without changing underlying model probabilities or retraining the classifier when suitable rules are available.

## Model inference and supervised learning

The [shared inference demonstration](Inference_Demonstration.ipynb) explains how the three trained models convert email inputs into binary classification predictions. It uses the original recorded testing outcomes rather than introducing a separate model or an additional testing experiment.

### Training and testing inputs

| Variable | Meaning | Role |
| :--- | :--- | :--- |
| `X_train` | Numerical representations of the 14,024 original training emails | Inputs from which the model learns |
| `y_train` | Corresponding actual class labels | Supervision during model training |
| `X_test` | Numerical representations of the 6,011 original testing emails | Inputs to the trained model during inference |
| `y_test` | Corresponding actual class labels | Ground truth used to evaluate predictions |
| `y_pred` | Predicted labels generated by the model | Compared with the actual testing labels |
| `y_prob` | Predicted phishing probabilities | Confidence scores, threshold decisions and ROC-AUC |

Each input row is aligned with its corresponding label. The labels are not part of the email's input feature vector.

For Logistic Regression and Random Forest, email text is converted into numerical TF-IDF features. The original vectoriser is fitted on the training data and then used to transform the testing emails without refitting. DistilBERT uses its tokenizer to produce token IDs and attention masks, which are processed by the transformer to generate contextual representations.

### From training to prediction

```text
TRAINING
Training emails -> Numerical representation -> X_train
                                                |
                                    y_train -> Model training
                                                |
                                           Trained model

INFERENCE AND EVALUATION
Testing emails -> Same input representation -> X_test
                                                |
                                                v
                                           Trained model
                                                |
                                     Predictions (y_pred, y_prob)
                                                |
                                    y_test -> Performance evaluation
```

During training, the model learns the relationship between the numerical training inputs and their actual labels. During inference, the trained model receives only the testing inputs and generates predictions. The actual testing labels are then used to assess the correctness of those predictions; they are not supplied as input features to the classifier.

For the original baselines, label 0 represents legitimate email and label 1 represents phishing email. Logistic Regression and Random Forest apply the 0.50 probability threshold. DistilBERT selects the class with the highest output logit, which corresponds to a 0.50 binary probability boundary (equal logits select class 0).

### Original recorded inference results

| Model | TP — legitimate | FP | FN | TN — phishing | Total predictions |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 3,583 | 17 | 71 | 2,340 | 6,011 |
| Random Forest | 3,536 | 64 | 191 | 2,220 | 6,011 |
| DistilBERT | 3,582 | 18 | 21 | 2,390 | 6,011 |

These results demonstrate the models' inference and evaluation workflow on the original held-out partition of the combined corpus. They are not a cross-dataset evaluation or a live deployment assessment.

## Reproducibility and execution

1. Read [DATASET.md](DATASET.md) for the source corpus information, original selected dataset and integrity requirements.
2. Select the appropriate model folder and consult its README and baseline configuration JSON.
3. Prepare the required Python environment using the relevant requirements file and compatible CPU or CUDA libraries.
4. Obtain the exact authorised research dataset and required original experiment artefacts. Preserve the recorded filenames, class labels and dataset partition.
5. Execute the numbered notebooks in their documented order, restoring the original model and required artefacts when an experiment depends on them.
6. Review the model's comparative summary and the shared inference demonstration.

The notebooks document the research implementation and recorded outputs. Full reproduction requires access to the expected datasets, saved artefacts and compatible software environment; some paths may require adapting to the execution environment. A baseline configuration JSON records the original parameters and metrics but does not contain the learned model weights.

### Repository resources

| Resource | Purpose |
| :--- | :--- |
| [Dataset documentation](DATASET.md) | Data provenance, preparation, labels, splits and access guidance |
| [Inference demonstration](Inference_Demonstration.ipynb) | Common machine learning and deep learning prediction workflow |
| Model-specific baseline JSON files | Original model settings, performance and reproducibility records |
| Requirements files | Dependencies for the respective experimental environments |
| [.gitignore](.gitignore) | Excludes generated, local, sensitive and unnecessary files |
| [MIT License](LICENSE) | Licence for repository code; third-party datasets and models retain their applicable terms |

## Technical skills demonstrated

| Area | Applied technologies and methods |
| :--- | :--- |
| Data engineering | Python, pandas, NumPy, dataset cleaning, stratified sampling and SHA-256 integrity verification |
| Natural language processing | TF-IDF, n-grams, sparse feature matrices, tokenisation and contextual language representations |
| Machine learning | scikit-learn, Logistic Regression, XGBoost Random Forest, regularisation and feature weighting |
| Deep learning | PyTorch, Hugging Face Transformers, DistilBERT fine-tuning and weighted cross-entropy loss |
| Explainable AI | Linear SHAP, Tree SHAP, Partition SHAP, signed contributions and feature-level error analysis |
| Model refinement | Bidirectional logit adjustment, probability thresholds, targeted oversampling, synthetic augmentation and counterfactual analysis |
| Evaluation | Confusion matrices, error-preservation criteria, precision, recall, F1-score, ROC-AUC and comparative visualisation |
| Research engineering | Jupyter notebooks, preserved baselines, documented configurations, integrity verification and reproducible evaluation workflows |

## Research contribution and interpretation

The experimental results show how model explanations can guide targeted improvements rather than serving solely as descriptions of existing predictions. The classification decision interventions are particularly relevant to resource-efficient model refinement, while the training-based approaches demonstrate how contextual evidence can influence learned classification behaviour.

This portfolio focuses on successful refinement configurations. It does not imply that every configuration investigated in the research improved performance. The reported outcomes are specific to the evaluated benchmark; source-specific corpus patterns, input truncation in DistilBERT and the need for independent evaluation on contemporary email datasets should be considered when interpreting potential operational use.

The project is intended for defensive email security research, academic reproducibility and applied AI demonstration.

## Author

**David Nwabuche**  
Master's in Applied Artificial Intelligence  
Instituto Politécnico do Cávado e do Ave (IPCA), Portugal

**Academic supervisor:** Prof. Sandro Carvalho
