# Dataset — Nazario–Enron Email Corpus

## Overview

The study uses a combined benchmark of 20,035 real-world emails for binary phishing detection. The same original dataset and stratified training/testing partition provide a consistent experimental reference for Logistic Regression, Random Forest and DistilBERT.

## Data sources

| Corpus | Classification | Original records | Final records |
| --- | --- | ---: | ---: |
| [Enron Email Corpus](https://www.cs.cmu.edu/~enron/) | Legitimate | 517,401 | 12,000 |
| [Nazario Phishing Corpus](https://www.monkey.org/~jose/phishing/) | Phishing | 12,010 | 8,035 |
| **Total** | | **529,411** | **20,035** |

The Enron collection was obtained from the 7 May 2015 release distributed by Carnegie Mellon University. The Nazario collection was obtained from 17 email archives maintained by José Nazario.

## Dataset preparation

- Extracted email bodies from the source archives, preserving source identifiers.
- Recovered text from HTML messages where non-empty plain-text content was unavailable. Scripts and style elements were excluded during conversion.
- Applied Unicode NFC, lowercase and whitespace normalisation for the preprocessing and duplicate-identification assessment.
- Removed empty and exact duplicate normalised email bodies, and assessed the 20–5,000-word length range.
- Applied fixed-seed sampling to reduce the substantial original difference in class representation.

The documented cleaning assessment retained 8,863 Nazario and 20,671 Enron candidate records. The preserved experimental dataset contains 8,035 phishing and 12,000 legitimate emails. These candidate counts are not the final experimental sample counts.

## Class distribution and experimental split

| Email class | Label | Training | Testing | Total |
| --- | ---: | ---: | ---: | ---: |
| Legitimate | 0 | 8,400 | 3,600 | 12,000 |
| Phishing | 1 | 5,624 | 2,411 | 8,035 |
| **Total** | | **14,024** | **6,011** | **20,035** |

- Training/testing allocation: approximately 70% / 30%.
- Partitioning method: stratified random split using the class labels.
- Random seed: `42`.
- Partition verification: no overlap between the original training and testing records.

The original partition is retained for comparative model evaluation.

## Model input

The Logistic Regression baseline selects the following two fields from the combined dataset without changing the original email texts or labels:

| Field | Type | Purpose |
| --- | --- | --- |
| `email_text` | String | Email content used as model input |
| `label` | Integer | Binary classification target: 0 = legitimate, 1 = phishing |

Additional source metadata is retained in the original dataset for traceability, but excluded from this classifier's input features.

## Reproducibility

To reproduce the recorded baseline, obtain the exact original combined research CSV, `Nazario_Enron_Email_Dataset.csv`, through an authorised source. Retain the original record order, email content and labels. The public source archives alone do not guarantee reconstruction of the exact selected records.

The original combined CSV was verified against the following SHA-256 fingerprint:

```text
8f0a3699c511b56c06d18929273daddf0966e38f2751130c091991c436f7b62f
```

The [Logistic Regression baseline notebook](Logistic_Regression/LR_01_Baseline_Development_and_Evaluation.ipynb) documents dataset validation, preparation, partitioning and integrity checks. It also verifies the absence of missing email texts, missing labels, empty email texts and exact duplicate email texts.

## Responsible use and interpretation

This repository is intended for defensive security research and model evaluation. Obtain the source material under its applicable access and usage terms. Do not commit raw email archives, personal information or active malicious links to the repository.

Because legitimate and phishing emails originate from different corpora, source-specific textual patterns may influence the classifiers. The results describe performance on the preserved benchmark; independent evaluation on contemporary and diverse email collections is needed before making operational deployment claims.
