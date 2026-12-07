# Chemical Data AI Readiness

An applied data-science project investigating how chemical data quality, traceability, missingness, and preprocessing choices affect the reliability of downstream machine-learning predictions.

> **Project status:** Step 01 (dataset understanding and audit) is complete. No baseline model, model comparison, or competition score is claimed yet.

> **Latest update (7 December 2026):** The supplementary-data audit notebook now includes canonical-SMILES overlap checks, source-shift comparisons, and chemical-space analysis for all four supplementary datasets.

## Research Question

Chemical and literature-derived datasets are often small, heterogeneous, incomplete, and inconsistently represented. This project asks:

**How can we assess whether chemical data are fit for machine learning, and how do data-cleaning and representation choices change model-based scientific judgments?**

The project does not aim to build a state-of-the-art molecular property predictor. Its main contribution is a reproducible evaluation of data readiness: what is present, what is missing, what is inconsistent, and which transformations improve or distort downstream analysis.

## Current Progress

| Stage | Status | Evidence |
|---|---|---|
| Step 01: Dataset overview, feature preparation, and data audit | Complete | See the Step 01 notebook index below |
| Step 02: Structure validation and canonicalization | Planned | Not yet implemented |
| Step 03: Classical and neural baselines | Planned | Not yet implemented |
| Step 04: Controlled data-processing experiments | Planned | Not yet implemented |

## Step 01 Notebooks

| Notebook | Purpose |
|---|---|
| [`01-Dataset Overview.ipynb`](step01/01-Dataset%20Overview.ipynb) | Schema inspection, missingness, duplicate checks, descriptive statistics, and target distributions |
| [`02-Classical Baseline.ipynb`](step01/02-Classical%20Baseline.ipynb) | SMILES-to-Morgan-fingerprint preparation and target-specific sample availability |
| [`03-Data Audit and Supplement Assessment.ipynb`](step01/03-Data%20Audit%20and%20Supplement%20Assessment.ipynb) | Updated supplementary dataset audit covering RDKit SMILES validation, canonical structure overlap, new-structure counts, chemical-space comparison, source shift, and potential unit inconsistencies |

The notebooks are exploratory and preparatory. Notebook 02 creates molecular features but does not establish a trained-model result. A written summary of the initial audit is available in [`docs/step01-data-audit.md`](docs/step01-data-audit.md). The revised audit findings and recommendations are available in [`2026.12.07-Audit Findings and Recommendations - Revised.pdf`](step01/2026.12.07-Audit%20Findings%20and%20Recommendations%20-%20Revised.pdf).

![Target availability and missing rates for the five polymer properties](figures/step01-target-availability.png)

## Dataset

Step 01 uses the public training files from the completed Kaggle competition [NeurIPS Open Polymer Prediction 2025](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025).

The data describe polymer structures with SMILES strings and five simulation-derived regression targets:

| Target | Meaning |
|---|---|
| `Tg` | Glass transition temperature |
| `FFV` | Fractional free volume |
| `Tc` | Thermal conductivity |
| `Density` | Polymer density |
| `Rg` | Radius of gyration |

The raw competition files are downloaded locally and are intentionally not redistributed in this repository. See [`step01/neurips-open-polymer-prediction-2025/README.md`](step01/neurips-open-polymer-prediction-2025/README.md) for the expected file layout.

## Step 01 Findings

- The training table contains **7,973 polymers and 7 columns**.
- The public test file in this local export contains only **3 unlabeled rows**, so it should not be treated as a representative holdout set.
- `id` and `SMILES` are complete, while target availability is highly unequal.
- There are no exact duplicate rows and no exact duplicate SMILES strings in the training file.
- Four target variables have more than 90% missing values. Dropping every incomplete row would remove most of the dataset.
- Target scales and distributions differ substantially, so each target requires its own validation strategy and preprocessing decisions.

The refreshed supplementary-data audit reports:

- **Dataset 1 (thermal conductivity):** 85.10% structural overlap with the main training data after canonical SMILES normalization, 129 unique structures, and an extended high-`Tc` tail up to 1.59.
- **Dataset 2 (structures only):** 7,174 unique canonical structures, of which 5,191 overlap with training and 1,983 are new. Its SMILES strings are slightly longer on average, but the chemical space is broadly comparable.
- **Dataset 3 (`Tg` labels):** no structural overlap with training after canonicalization. Its mean `Tg` is higher (135.70 versus 96.45), indicating a related but shifted data source.
- **Dataset 4 (`FFV` labels):** no structural overlap with training, while its `FFV` distribution remains close to the training data, apart from the absence of extreme high-`FFV` values.

These results describe data compatibility and potential source shift only; they do not establish that combining the supplementary datasets improves model performance.

| Target | Observed Samples | Missing Rate | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|---:|
| `Tg` | 511 | 93.59% | -148.03 | 74.04 | 472.25 |
| `FFV` | 7,030 | 11.83% | 0.2270 | 0.3643 | 0.7771 |
| `Tc` | 737 | 90.76% | 0.0465 | 0.2360 | 0.5240 |
| `Density` | 613 | 92.31% | 0.7487 | 0.9482 | 1.8410 |
| `Rg` | 614 | 92.30% | 9.7284 | 15.0522 | 34.6729 |

These observations are descriptive. They do not establish causality or model performance.

## Repository Structure

```text
.
├── AI_USE_DECLARATION.md
├── README.md
├── requirements.txt
├── docs/
│   └── step01-data-audit.md
├── figures/
│   └── step01-target-availability.png
├── src/
│   └── make_step01_figure.py
├── step01/
│   ├── 01-Dataset Overview.ipynb
│   ├── 02-Classical Baseline.ipynb
│   ├── 03-Data Audit and Supplement Assessment.ipynb
│   └── neurips-open-polymer-prediction-2025/
│       └── README.md
├── step02/
├── step03/
└── step04/
```

Empty future-stage directories are not tracked by Git until they contain work.

## Reproduce Step 01

1. Create and activate a Python environment.

   ```bash
   python -m venv .venv
   source .venv/Scripts/activate
   ```

2. Install the project dependencies.

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

3. Download the competition files from Kaggle and place them at:

   ```text
   step01/neurips-open-polymer-prediction-2025/train.csv
   step01/neurips-open-polymer-prediction-2025/test.csv
   step01/neurips-open-polymer-prediction-2025/sample_submission.csv
   step01/neurips-open-polymer-prediction-2025/train_supplement/
   ```

4. Start Jupyter and run the notebook from top to bottom.

   ```bash
   jupyter lab
   ```

The notebooks use paths relative to the `step01` directory and do not depend on a machine-specific absolute path.

## Planned Work

1. Validate SMILES parsing and compare raw versus canonical structures.
2. Quantify missingness patterns and conflicts across targets and supplementary sources.
3. Build reproducible per-target baselines with fixed train/validation splits.
4. Introduce one neural baseline without making model complexity the main contribution.
5. Run controlled experiments in which only the data version changes.
6. Evaluate whether apparent score gains are scientifically defensible.

## Scope and Non-Claims

This repository currently demonstrates data understanding and auditing, not predictive success. In particular:

- No competition leaderboard result is reported.
- The small public test table is not used as evidence of generalization.
- The notebook is a preparatory exercise, not a complete thesis contribution.
- The project does not yet establish which preprocessing choices improve real chemical predictions.

## AI Use

Generative AI was used as an assistant for drafting, code review, documentation, and reproducibility checks. The author remains responsible for verifying data provenance, calculations, interpretations, and all submitted work. Full disclosure is provided in [`AI_USE_DECLARATION.md`](AI_USE_DECLARATION.md).

## Author

**Cai Xiaocheng**  
GitHub: [CaiXiaocheng-Stephy](https://github.com/CaiXiaocheng-Stephy)

