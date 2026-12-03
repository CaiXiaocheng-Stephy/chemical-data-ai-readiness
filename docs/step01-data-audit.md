# Step 01: Dataset Understanding and Audit

## Objective

The first stage establishes a factual basis for later AI-readiness work. It does not train a model. Instead, it examines whether the dataset schema is complete, how target labels are distributed, whether exact duplicates exist, and which data-quality risks require explicit treatment in later experiments.

The main research principle is to separate **data suitability** from **model performance**. A model can produce a low error on a dataset that is still unsuitable for a scientific conclusion if labels are sparse, sources are mixed, structures are inconsistently represented, or evaluation leakage is present.

## Data Source

The current exercise uses the public training files from the completed Kaggle competition:

- [NeurIPS Open Polymer Prediction 2025](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025)

The main input is a polymer structure represented as a SMILES string. The five regression targets are glass transition temperature (`Tg`), fractional free volume (`FFV`), thermal conductivity (`Tc`), density (`Density`), and radius of gyration (`Rg`).

## Audit Checks

The notebook performs the following checks:

1. Load the training and public test tables from repository-relative paths.
2. Inspect the schema, data types, and non-null counts.
3. Quantify missing values for every column.
4. Review descriptive statistics for all numeric columns.
5. Check for exact duplicate rows.
6. Check for exact duplicate SMILES strings.
7. Plot the distribution of each target using its observed samples.

## Observed Results

### Dataset size

| File | Rows | Columns |
|---|---:|---:|
| `train.csv` | 7,973 | 7 |
| `test.csv` | 3 | 2 |

The public test export is very small and should be treated as a sample or placeholder rather than a reliable estimate of hidden-test performance.

### Missing labels

| Column | Missing Count | Missing Rate |
|---|---:|---:|
| `id` | 0 | 0.00% |
| `SMILES` | 0 | 0.00% |
| `Tg` | 7,462 | 93.59% |
| `FFV` | 943 | 11.83% |
| `Tc` | 7,236 | 90.76% |
| `Density` | 7,360 | 92.31% |
| `Rg` | 7,359 | 92.30% |

Missingness is not a minor preprocessing detail. A complete-case analysis would discard most rows. Future work therefore needs target-specific supervision counts and a defensible strategy for multi-target learning with partially observed labels.

### Target ranges

| Target | Count | Mean | Standard Deviation | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| `Tg` | 511 | 96.45 | 111.23 | -148.03 | 74.04 | 472.25 |
| `FFV` | 7,030 | 0.3672 | 0.0296 | 0.2270 | 0.3643 | 0.7771 |
| `Tc` | 737 | 0.2563 | 0.0895 | 0.0465 | 0.2360 | 0.5240 |
| `Density` | 613 | 0.9855 | 0.1462 | 0.7487 | 0.9482 | 1.8410 |
| `Rg` | 614 | 16.4198 | 4.6086 | 9.7284 | 15.0522 | 34.6729 |

The target scales differ by several orders of magnitude, so a single unscaled target loss would be inappropriate. The wide `Tg` range and the high values in several targets should be investigated scientifically before being labelled as errors.

### Duplicate checks

- Exact duplicate rows: **0**
- Exact duplicate SMILES strings: **0**

This rules out simple repeated records, but it does not establish structural uniqueness. Different SMILES strings can represent the same molecule. Canonicalization and molecular fingerprints are required in a later stage.

### Missingness patterns

The most common pattern is a row with `FFV` observed while `Tg`, `Tc`, `Density`, and `Rg` are missing: **6,681 rows**. This reinforces that the dataset is not a conventional fully labelled multi-output table.

## Interpretation

The data are suitable for a Step 01 audit because the key limitations are visible and measurable. However, the current evidence is not sufficient to support model-performance claims. Before modeling, the project should:

1. Verify chemical structure parsing and canonicalize SMILES.
2. Compare missingness and distributions across the main and supplementary data sources.
3. Investigate extreme target values with chemical context rather than automatic removal.
4. Define fixed validation splits before comparing preprocessing choices.
5. Report sample counts alongside every performance metric.

## Next Stage

Step 02 should focus on:

- RDKit parsing success and failure cases;
- canonical-SMILES duplicate discovery;
- label conflicts for equivalent structures;
- supplementary-source compatibility;
- target-specific outlier review;
- an explicit data-version and transformation log.

