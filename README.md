# Chemical Data AI Readiness

An applied data-science project investigating how chemical data quality, traceability, missingness, and preprocessing choices affect the reliability of downstream machine-learning predictions.

> **Project status:** Step 01 includes dataset understanding, a supplementary-data audit, and a fixed classical baseline with internal validation. No model comparison, competition score, or external-generalization claim is made.

> **Latest update (13 December 2026):** Step 01 now includes a cross-source consistency analysis (notebook 06) that reuses the duplicate-measurement method of Landrum & Riniker (2024) to quantify agreement between the main training data and the supplementary sources.
>
> **Update (7 December 2026):** Step 01 now includes an executed train-only classical baseline notebook and a separate notebook that applies the frozen models to the small unlabeled test table.

## Research Question

Chemical and literature-derived datasets are often small, heterogeneous, incomplete, and inconsistently represented. This project asks:

**How can we assess whether chemical data are fit for machine learning, and how do data-cleaning and representation choices change model-based scientific judgments?**

The project does not aim to build a state-of-the-art molecular property predictor. Its main contribution is a reproducible evaluation of data readiness: what is present, what is missing, what is inconsistent, and which transformations improve or distort downstream analysis.

## Current Progress

| Stage | Status | Evidence |
|---|---|---|
| Step 01: Dataset overview, feature preparation, and data audit | Complete | See the Step 01 notebook index below |
| Step 02: Structure validation and canonicalization | Planned | Not yet implemented |
| Step 03: Initial classical baseline | Complete | Notebooks 04 and 05 |
| Step 03: Model comparison and neural baseline | Planned | Not yet implemented |
| Step 04: Controlled data-processing experiments | Planned | Not yet implemented |
| Cross-source consistency analysis | Complete | Notebook 06 |

## Step 01 Notebooks

| Notebook | Purpose |
|---|---|
| [`01-Dataset Overview.ipynb`](step01/01-Dataset%20Overview.ipynb) | Schema inspection, missingness, duplicate checks, descriptive statistics, and target distributions |
| [`02-Classical Baseline.ipynb`](step01/02-Classical%20Baseline.ipynb) | SMILES-to-Morgan-fingerprint preparation and target-specific sample availability |
| [`03-Data Audit and Supplement Assessment.ipynb`](step01/03-Data%20Audit%20and%20Supplement%20Assessment.ipynb) | Updated supplementary dataset audit covering RDKit SMILES validation, canonical structure overlap, new-structure counts, chemical-space comparison, source shift, and potential unit inconsistencies |
| [`04-Classical Baseline-Train_Only.ipynb`](step01/04-Classical%20Baseline-Train_Only.ipynb) | Per-target Morgan-fingerprint features and random-forest models using a fixed 80/20 internal validation split |
| [`05-Test Prediction.ipynb`](step01/05-Test%20Prediction.ipynb) | Loads the frozen models from notebook 04 and generates predictions for the three unlabeled test rows |
| [`06-Cross-Source Consistency Analysis.ipynb`](step01/06-Cross-Source%20Consistency%20Analysis.ipynb) | Quantifies cross-source consistency between train and the supplement datasets using duplicate-measurement Δ analysis and frozen-model probes (inference only) |

Notebooks 04 and 05 form a reproducible train-then-predict sequence. Notebook 04 trains one model per target on rows with observed labels and saves the fitted models, configuration, and validation metrics locally. Notebook 05 loads those frozen artifacts and produces both long- and wide-format predictions. Notebook 06 consumes the same frozen artifacts without retraining: it pairs train with dataset 1 on canonical SMILES to test label provenance, probes supplementary sources with the frozen models to measure cross-source consistency, and audits structural overlap between all sources. A written summary of the initial audit is available in [`docs/step01-data-audit.md`](docs/step01-data-audit.md). The revised audit findings and recommendations are available in [`2026.12.07-Audit Findings and Recommendations - Revised.pdf`](step01/2026.12.07-Audit%20Findings%20and%20Recommendations%20-%20Revised.pdf). The revised audit findings and recommendations are available in [`2026.12.07-Audit Findings and Recommendations - Revised.pdf`](step01/2026.12.07-Audit%20Findings%20and%20Recommendations%20-%20Revised.pdf).

![Target availability and missing rates for the five polymer properties](figures/step01-target-availability.png)

## Classical Baseline Validation

Notebook 04 uses 2,048-bit Morgan fingerprints (`radius=2`) and `RandomForestRegressor(n_estimators=100)`. A fixed random 80/20 split is created at the row level; each target model is then trained only on rows with an observed value for that target. Consequently, target-specific train and validation counts differ.

| Target | Train N | Validation N | MAE | RMSE | R2 |
|---|---:|---:|---:|---:|---:|
| `Tg` | 424 | 87 | 47.167 | 61.025 | 0.642 |
| `FFV` | 5,611 | 1,419 | 0.00748 | 0.01192 | 0.803 |
| `Tc` | 592 | 145 | 0.03316 | 0.04786 | 0.703 |
| `Density` | 490 | 123 | 0.04759 | 0.08084 | 0.670 |
| `Rg` | 490 | 124 | 1.785 | 2.833 | 0.670 |

These are internal validation results only. They are not Kaggle leaderboard scores or evidence of performance on new chemical distributions. The public test table contains only three rows and no target labels, so notebook 05 validates the prediction workflow but cannot be used to calculate MAE, RMSE, or R2.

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

Notebook 06 quantifies this compatibility with two readouts. First, the 737 polymers observed in both train and dataset 1 show per-value Tc agreement of 99.6%, with a mean absolute difference of 0.0002 K, indicating that the train `Tc` labels are inherited from dataset 1 (three anomalous pairs differ). Second, frozen-model probes compare each supplementary source against the train-internal validation reference: dataset 1 (Tc) is at 0.83× the reference MAE, dataset 4 (FFV) at 0.97×, while dataset 3 (Tg) is at 1.32× with an R² drop from 0.64 to 0.39, indicating that the dataset 3 `Tg` labels follow a different measurement scale and should not be merged blindly. Probe errors measure cross-source consistency, not generalization ability.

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
│   ├── 04-Classical Baseline-Train_Only.ipynb
│   ├── 05-Test Prediction.ipynb
│   ├── 06-Cross-Source Consistency Analysis.ipynb
│   └── neurips-open-polymer-prediction-2025/
│       └── README.md
├── step02/
├── step03/
└── step04/
```

Empty future-stage directories are not tracked by Git until they contain work.

Notebook 04 creates `step01/baseline_artifacts/` locally, including the fitted model bundle and prediction tables. Notebook 06 creates `step01/cross_source_artifacts/` with the consistency tables. Both artifact directories are excluded from version control.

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

4. Start Jupyter from the `step01` directory.

   ```bash
   cd step01
   jupyter lab
   ```

5. In `04-Classical Baseline-Train_Only.ipynb`, run all cells from top to bottom. This creates `baseline_artifacts/`.
6. In `05-Test Prediction.ipynb`, run all cells from top to bottom to load the frozen models and write test predictions.
7. In `06-Cross-Source Consistency Analysis.ipynb`, run all cells from top to bottom to reproduce the cross-source consistency analysis; it reads the frozen artifacts from step 5 and writes `cross_source_artifacts/`.

The notebooks use the current `step01` working directory and do not depend on a machine-specific absolute path.

## Planned Work

1. Validate SMILES parsing and compare raw versus canonical structures.
2. Quantify missingness patterns and conflicts across targets and supplementary sources.
3. Extend baseline evaluation beyond the current fixed random split, including target-aware validation and repeated seeds.
4. Introduce one neural baseline without making model complexity the main contribution.
5. Run controlled experiments in which only the data version changes.
6. Evaluate whether apparent score gains are scientifically defensible.

## Scope and Non-Claims

This repository demonstrates data understanding, auditing, and an initial internally validated baseline. It does not claim predictive success on unseen chemical data. In particular:

- No competition leaderboard result is reported.
- Internal validation metrics are not external-test performance.
- The three-row public test table is used only to verify the prediction workflow, not to estimate generalization.
- The repository is a work in progress, not a complete thesis contribution.
- The project does not yet establish which preprocessing choices improve real chemical predictions.

## AI Use

Generative AI was used as an assistant for drafting, code review, documentation, and reproducibility checks. The author remains responsible for verifying data provenance, calculations, interpretations, and all submitted work. Full disclosure is provided in [`AI_USE_DECLARATION.md`](AI_USE_DECLARATION.md).

## Author

**Cai Xiaocheng**  
GitHub: [CaiXiaocheng-Stephy](https://github.com/CaiXiaocheng-Stephy)

