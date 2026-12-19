# Chemical Data AI Readiness

An applied data-science project investigating how chemical data quality, traceability, missingness, and preprocessing choices affect the reliability of downstream machine-learning predictions.

> **Project status:** Step 01 includes dataset understanding, a supplementary-data audit, and a fixed classical baseline with internal validation. No model comparison, competition score, or external-generalization claim is made.

> **Latest update (19 December 2026):** Step 01 now includes a reweighting experiment (notebook 09) that sweeps the share of each supplementary source on the frozen scaffold partition and fits the exponential loss law from Ye et al. (2024). Dataset 4 helps FFV at every share and has not reached its floor at 0.75; dataset 1 has a small low-share benefit for Tc that reverses at higher shares; dataset 3 is negative as a whole but its 18 far-cluster rows beat the baseline by 4.58 seed spreads, falsifying the consistency gate for this split. The three rounds shared with notebook 08 agree within the combined seed band. Notebook 08's controlled addition test (17 December) adopted dataset 4 → `FFV` (**+0.187 R2**) and rejected dataset 3 → `Tg` (**−0.019**) and dataset 1 → `Tc` (**−0.002**), with those rejections predictable from a label-free divergence score before fitting.
>
> **Update (16 December 2026):** Step 01 now includes a written conversion log for dataset 1 ([`docs/dataset1-conversion-log.md`](docs/dataset1-conversion-log.md), plus [`EN`](docs/dataset1-conversion-log-EN.md) / [`PDF`](docs/dataset1-conversion-log-EN.pdf)). It covers structural overlap (737 shared, 129 novel), the three discrepant label pairs and which aggregation rule explains them, two-sample KS with a tie-aware permutation p, the high-value tail, and the checklist derived from Parrondo-Pizarro et al. (2025). Dataset 1 remains **on hold** for integration until the legacy simulation metadata and the canonical-key mapping are verified.
>
> **Update (15 December 2026):** Step 01 now includes a split-strategy comparison (notebook 07) that measures how much the fixed random split in notebook 04 overstates validation R2. Four partitions are compared on an identical model, feature set and metric: random, Murcko-scaffold, Butina-cluster, and UMAP+KMeans. All five targets show inflation.
>
> **Update (13 December 2026):** Step 01 now includes a cross-source consistency analysis (notebook 06) that reuses the duplicate-measurement method of Landrum & Riniker (2024) to quantify agreement between the main training data and the supplementary sources.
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
| Step 02: Structure validation and canonicalization | Complete | Notebook 03 in `step02/`; cross-source checks in notebook 06 |
| Step 03: Initial classical baseline | Complete | Notebooks 04 and 05 in `step03/` |
| Step 03: Model comparison and neural baseline | Planned | Not yet implemented |
| Step 04: Controlled data-processing experiments | Complete | Notebooks 08 and 09 in `step04/` |
| Cross-source consistency analysis | Complete | Notebook 06 |
| Split-strategy comparison | Complete | Notebook 07 |
| Data-addition experiment | Complete | Notebook 08 |
| Reweighting experiment | Complete | Notebook 09 |
| Dataset 1 conversion log | Complete (integration on hold) | `docs/dataset1-conversion-log.md` |

## Notebooks by Stage

| Notebook | Purpose |
|---|---|
| [`01-Dataset Overview.ipynb`](step01/01-Dataset%20Overview.ipynb) | Schema inspection, missingness, duplicate checks, descriptive statistics, and target distributions |
| [`02-Classical Baseline.ipynb`](step01/02-Classical%20Baseline.ipynb) | SMILES-to-Morgan-fingerprint preparation and target-specific sample availability |
| [`03-Data Audit and Supplement Assessment.ipynb`](step02/03-Data%20Audit%20and%20Supplement%20Assessment.ipynb) | Updated supplementary dataset audit covering RDKit SMILES validation, canonical structure overlap, new-structure counts, chemical-space comparison, source shift, and potential unit inconsistencies |
| [`04-Classical Baseline-Train_Only.ipynb`](step03/04-Classical%20Baseline-Train_Only.ipynb) | Per-target Morgan-fingerprint features and random-forest models using a fixed 80/20 internal validation split |
| [`05-Test Prediction.ipynb`](step03/05-Test%20Prediction.ipynb) | Loads the frozen models from notebook 04 and generates predictions for the three unlabeled test rows |
| [`06-Cross-Source Consistency Analysis.ipynb`](step01/06-Cross-Source%20Consistency%20Analysis.ipynb) | Quantifies cross-source consistency between train and the supplement datasets using duplicate-measurement Δ analysis and frozen-model probes (inference only) |
| [`07-Split-Strategy-Comparison.ipynb`](step01/07-Split-Strategy-Comparison.ipynb) | Compares random, scaffold, Butina-cluster and UMAP splits under an identical model and metric to quantify how much each partition changes validation R2 |
| [`08-Data-Addition-Experiment.ipynb`](step04/08-Data-Addition-Experiment.ipynb) | Holds the notebook 07 scaffold partition fixed and adds supplementary rows one source at a time, to measure whether more data of the same property helps or hurts on the main-table validation fold |
| [`09-Reweighting-Experiment.ipynb`](step04/09-Reweighting-Experiment.ipynb) | Sweeps the share of each supplementary source at the 14-cluster × source granularity, fits the exponential loss law, and tests the consistency gate set by notebook 06 |

Notebooks 04 and 05 form a reproducible train-then-predict sequence. Notebook 04 trains one model per target on rows with observed labels and saves the fitted models, configuration, and validation metrics locally. Notebook 05 loads those frozen artifacts and produces both long- and wide-format predictions. Notebook 06 consumes the same frozen artifacts without retraining: it pairs train with dataset 1 on canonical SMILES to test label provenance, probes supplementary sources with the frozen models to measure cross-source consistency, and audits structural overlap between all sources. A written summary of the initial audit is available in [`docs/step01-data-audit.md`](docs/step01-data-audit.md). The revised audit findings and recommendations are available in [`2026.12.07-Audit Findings and Recommendations - Revised.pdf`](step01/2026.12.07-Audit%20Findings%20and%20Recommendations%20-%20Revised.pdf).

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

## Split-Strategy Comparison

The random 80/20 split above is a row-level split, so near-duplicate polymers can land on both sides of it. Notebook 07 holds the model, features and metric fixed and changes only the partition, which isolates how much of the reported R2 comes from the split itself.

Four partitions are compared. `random` is the reference used in notebook 04. `scaffold` groups by Bemis-Murcko scaffold. `cluster` groups by Butina hierarchical clustering on Tanimoto distance at a cutoff of 0.4. `umap` embeds the precomputed distance matrix into two dimensions and clusters the embedding with KMeans. The three grouped partitions are each reduced to 14 blocks so that partition granularity cannot be mistaken for leakage.

| Target | R2 random | R2 scaffold | R2 cluster | R2 umap | Inflation |
|---|---:|---:|---:|---:|---:|
| `Tg` | 0.603 | 0.181 | 0.587 | 0.088 | 0.52 |
| `FFV` | 0.708 | 0.336 | 0.171 | 0.591 | 0.54 |
| `Tc` | 0.710 | 0.606 | 0.077 | 0.023 | 0.69 |
| `Density` | 0.674 | 0.305 | 0.098 | 0.277 | 0.58 |
| `Rg` | 0.677 | 0.638 | 0.343 | 0.071 | 0.61 |

`Inflation` is the largest R2 drop from `random` across the three grouped columns, so it is the worst-case correction rather than the average one.

The mechanism is visible before any model is fitted. For each validation molecule, the largest Tanimoto similarity to any training molecule has a 95th percentile of **1.000** under the random split, meaning at least 5% of the validation set has an exact structural duplicate in training. The same statistic is 0.772 for scaffold, 0.617 for cluster and 0.752 for umap.

Three findings follow, and the third is a limitation rather than a result.

1. **The random split overstates R2 by 0.52 to 0.69 across all five targets.** Every grouped column is lower than `random` on every target, and all fifteen delta values are negative. The correction is a property of the partition, not of the model.
2. **Scaffold separation works on this data but does not rank above the other regroupings.** The scaffold p95 sits 0.228 below random, well past the reporting threshold, so the scaffold column is a genuine structure split. It sits only 0.020 above umap, which is too close to support the claim that one is stricter than the other.
3. **The ordering of the three regroupings is not reportable yet.** Each grouped column is a single run, and block sizes span 301 to 1,359 molecules, so a different choice of validation blocks moves R2 by more than the difference between strategies. Cluster is the worst split for `Tc` (0.077 against 0.606 for scaffold) and the best for `Tg` (0.587 against 0.181). Block rotation, five folds per grouping, is the next change and will attach error bars to these columns.

Scaffold degeneracy was 0.3% (22 rows with three or fewer heavy atoms or an empty Murcko scaffold); those rows are kept as unique singleton groups so they cannot leak across the split. The largest Butina cluster holds 2.5% of the data and the largest UMAP cluster 17.0%. All twenty target-split cells pass the 50-row minimum validation requirement, with validation sets of 102 to 1,405 rows.

![Validation R2 by target and split strategy](figures/split-r2-comparison.png)

Notebook 07 is the first result in this repository that changes the interpretation of an earlier one: the baseline numbers in the section above should be read as the random-split case, not as an estimate of generalization.

## Data-Addition Experiment

Notebook 06 showed that the supplementary sources behave very differently when probed by a frozen main-table model: dataset 4 tracks the reference at 0.97× MAE, dataset 1 at 0.83×, and dataset 3 at 1.32×. Notebook 08 turns that diagnostic into a decision by actually adding each source to training.

The design holds everything except the training supply fixed: the scaffold partition written by notebook 07 is read from disk, not rebuilt, and the same validation rows are scored in every version. Five forest seeds are fit per cell, so each number is a mean with a spread. A leakage guard removes any supplementary row whose canonical SMILES or Murcko scaffold already occurs in the frozen validation fold.

| Target | Version | N train | R2 | Δ R2 | Δ MAE % |
|---|---|---:|---:|---:|---:|
| `Tc` | train | 590 | 0.5962 | — | — |
| `Tc` | + dataset 1 | 873 | 0.5941 | −0.0021 | +2.58 |
| `Tg` | train | 409 | 0.1717 | — | — |
| `Tg` | + dataset 3 (all) | 455 | 0.1531 | −0.0185 | −0.38 |
| `Tg` | + dataset 3 (filtered) | 420 | 0.1635 | −0.0082 | +0.35 |
| `FFV` | train | 5,625 | 0.3264 | — | — |
| `FFV` | + dataset 4 | 6,484 | 0.5129 | **+0.1865** | −16.65 |

Four things are worth stating.

1. **Dataset 4 is adopted; datasets 1 and 3 are rejected.** Only dataset 4 clears both R2 and MAE in the useful direction, and it clears them by an order of magnitude more than the others move: 859 rows against a 5,625-row base buy +0.187 R2.
2. **Zero structural overlap is not what separates good from bad additions.** Dataset 1 and dataset 4 both overlap training by zero molecules, yet one does nothing and one helps substantially. What separates them is whether the source sits where the main table has explanatory support.
3. **Dataset 3 loses even where it should help most.** It has no canonical or scaffold collision with the validation fold, all 46 rows are admitted, and it still loses on the main fold at every proximity cut tried (0.3 through 0.7). Filtering out its chemically distant rows recovers roughly half the loss without turning it into a gain, so the conclusion is not "strip the outliers and merge" — it is that 46 rows cannot pay for themselves at this sample size.
4. **The rejection was predictable before the model ran.** A label-free domain-classifier divergence (Score X, the covariate-only variant from Shen et al. 2024) ranks the three sources exactly as the measured deltas do: dataset 3 is the most divergent (0.724), dataset 1 intermediate (0.649), dataset 4 the closest (0.566). The 06 probe ratio gives the same ranking (1.319 / 0.829 / 0.969). Because Score X needs no labels, the same rule can screen the next source before committing compute to a training run.

![Validation R2 by data version and target](figures/addition-r2.png)

One caveat governs the magnitudes. The single-cell seed spread on `Tg` is 0.006 to 0.016, which is the same size as the dataset 3 effect. The sign of that effect is stable across six configurations and is corroborated by two independent divergence measures, so it is reported as a directional result rather than a measured quantity. The dataset 4 gain is far outside seed noise and is not subject to this caveat.

A control confirms the pipeline: the notebook's `train` rows reproduce notebook 07's scaffold column to four decimals when 07's single-seed configuration is used, so the small offsets between the two notebooks are a seed-policy difference (07 fits once at seed 42; 08 averages five seeds) and not a divergence in the feature or model path.

## Reweighting Experiment

Notebook 08 measured two shares per source: zero and one. Notebook 09 fills in the curve. The scaffold partition from 07 and the leakage guard from 08 are read from disk unchanged; the only moving part is the share of the supplementary source in the training bootstrap. Each round fits five forest seeds and the fitted object is validation MSE, because the exponential loss law from Ye et al. (2024) is defined on loss rather than R2.

The consistency gate from notebook 06 is applied before fitting: a source with a probe ratio above 1.2 is locked. Only dataset 3 is locked (1.319); dataset 1 (0.829) and dataset 4 (0.969) are free. The 20 rounds are a fixed grid, not an adaptive search — the `Tg` seed spread is the same size as the dataset 3 effect, so an adaptive search would follow noise.

| Source → target | Best round | Share | Δ R2 | In seed spreads |
|---|---|---:|---:|---:|
| Dataset 4 → `FFV` | whole source | 0.75 | **+0.2313** | +31.65 |
| Dataset 1 → `Tc` | whole source | 0.10 | +0.0109 | +3.82 |
| Dataset 3 → `Tg`, far clusters only | 18 rows | 0.101 | +0.0667 | +4.58 |
| Dataset 3 → `Tg`, whole source | 46 rows | 0.101 | −0.0160 | −1.07 |

Three results change the reading of notebook 08.

1. **Dataset 4 has not reached its floor.** R2 rises from 0.326 at zero share to 0.557 at 0.75, and the fitted exponential has its minimum at `r ≈ 0.9`, outside the tested range. Notebook 08's +0.187 at its 0.132 share is not a ceiling; it is a point on a still-rising curve.
2. **Dataset 1 has a narrow low-share benefit.** At 0.10 it gains 3.82 seed spreads, at 0.20 it is flat, and at 0.324 and 0.50 it loses. Notebook 08 tested only the losing end. The fitted law calls the source harmful overall (`t = +3.61`), but that sign hides the low-share point, so both are reported.
3. **The consistency gate is falsified for this split.** The rule was written before the run: a locked source that beats the baseline by two seed spreads in any probe round means the gate is wrong. Dataset 3's 18 far-cluster rows clear that bar at 4.58 spreads, raising `Tg` from 0.1659 to 0.2326 at the same share where all 46 rows lose. Its 28 near-cluster rows fall to 0.1227 — a 7.45-spread gap in RMSE between the two halves. This reverses notebook 08's row-level reading, where proximity filtering made the loss smaller. The two cuts are different (Tanimoto row-level versus UMAP block-level), so both can hold. Dataset 3 as a whole remains negative at every whole-source share tried; the cluster probe is a separate finding, not a reinstatement of the source.

| Source → target | Law fit r2 | Fitted `t` | Shape supported | Reading |
|---|---:|---:|---|---|
| Dataset 4 → `FFV` | 0.9443 | −16.87 | yes | Helps; minimum beyond the tested range |
| Dataset 1 → `Tc` | 0.7441 | +3.61 | no | Hurts overall; low-share point not represented |
| Dataset 3 → `Tg` | 0.867 | +0.168 | not testable | Only three whole-source points |

![Validation loss against supplementary share](figures/reweight-loss-vs-r.png)

The three rounds shared with notebook 08 agree within the combined seed spread of the two notebooks (0.0032 on `Tg`, 0.0044 on `Tc`, 0.0188 on `FFV`, against bands of 0.0138, 0.0127 and 0.0254). The larger `FFV` offset comes from construction: 08 appends rows, 09 upsamples them through sample weights to the same realised share.

Two limits apply. Sample weights upsample rows rather than enlarge the source, so a forest that memorises repeated rows can move either way for reasons unrelated to the reference distribution. And the fitted `t` describes this split and this model, not a property of the source — Ye et al. report that mixture rankings change with model size and training length.

![Supplementary rows per cluster and target](figures/reweight-cells.png)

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
│   ├── dataset1-conversion-log.md
│   ├── dataset1-conversion-log-EN.md
│   ├── dataset1-conversion-log-EN.pdf
│   └── step01-data-audit.md
├── figures/
│   ├── addition-r2.png
│   ├── d3-proximity.png
│   ├── d3-threshold-sensitivity.png
│   ├── reweight-cells.png
│   ├── reweight-loss-vs-r.png
│   ├── split-r2-comparison.png
│   └── step01-target-availability.png
├── src/
│   └── make_step01_figure.py
├── step01/
│   ├── 01-Dataset Overview.ipynb
│   ├── 02-Classical Baseline.ipynb
│   ├── 06-Cross-Source Consistency Analysis.ipynb
│   ├── 07-Split-Strategy-Comparison.ipynb
│   ├── reference/
│   │   ├── Combining IC50 or Ki Values from Different Sources Is a Source of Significant Noise.pdf
│   │   ├── Data Mixing Laws.pdf
│   │   ├── Enhancing molecular property prediction.pdf
│   │   ├── Guo, Q., Hernandez-Hernandez, S., & Ballester, P. J. (2024). Scaffold Splits Overestimate Virtual Screening Performance..pdf
│   │   └── The Data Addition Dilemma.pdf
│   └── neurips-open-polymer-prediction-2025/
│       └── README.md
├── step02/
│   └── 03-Data Audit and Supplement Assessment.ipynb
├── step03/
│   ├── 04-Classical Baseline-Train_Only.ipynb
│   └── 05-Test Prediction.ipynb
└── step04/
    ├── 08-Data-Addition-Experiment.ipynb
    └── 09-Reweighting-Experiment.ipynb
```

Empty future-stage directories are not tracked by Git until they contain work.

Notebook 03 is a read-only audit and writes no artifact directory. Notebook 04 creates `step01/baseline_artifacts/` locally, including the fitted model bundle and prediction tables. Notebook 06 creates `step01/cross_source_artifacts/` with the consistency tables. Notebook 07 creates `step01/split_artifacts/` with the comparison tables and the saved split indices. Notebook 08 creates `step01/addition_artifacts/` and reads the split indices written by 07. Notebook 09 creates `step01/reweight_artifacts/` and reads the split indices and cluster ids written by 07. The five notebooks under `step02/`, `step03/` and `step04/` keep their inputs and outputs under `step01/`, so moving them did not move any data. All five artifact directories are excluded from version control.

Five papers in `step01/reference/` are tracked. The scaffold-split study motivates notebook 07, the duplicate-measurement method is reused in notebook 06, the consistency framework underpins the dataset 1 conversion log, and the last two underpin notebooks 08 and 09. Written summaries are stored alongside the notebooks:
- [`Guo et al. (2024) Scaffold Splits Overestimate Virtual Screening Performance-论文总结与复用方法.docx`](step01/Guo%20et%20al.%20(2024)%20Scaffold%20Splits%20Overestimate%20Virtual%20Screening%20Performance-%E8%AE%BA%E6%96%87%E6%80%BB%E7%BB%93%E4%B8%8E%E5%A4%8D%E7%94%A8%E6%96%B9%E6%B3%95.docx) — nine sections: literature context, core claim, experimental design, results, author conclusions, six reusable methods, five parts that do not transfer, next steps, references. The section on fingerprint width matters for notebook 07: the paper uses 256-bit fingerprints while this project uses 2,048 bits, so the leakage diagnostic here reports a lower maximum Tanimoto for the same structural overlap. A lower p95 is therefore not evidence of a cleaner split.
- The duplicate-measurement summary used by notebook 06 follows the same structure.
- [`Parrondo-Pizarro et al. (2025)`](step01/reference/Enhancing%20molecular%20property%20prediction.pdf) — *J. Cheminform.* 17:163, the data consistency assessment framework. Its operational rule is used throughout the conversion log: datasets spanning distinct chemical space with consistent shared-compound annotations reflect different sampling and can be merged, whereas datasets covering similar chemical space with systematically offset shared-compound annotations reflect different measurement conditions and must be modelled separately.
- [`Shen, Raji & Chen (2024)`](step01/reference/The%20Data%20Addition%20Dilemma.pdf) — *Proceedings of Machine Learning Research* 252:1–43 (MLHC). Formalises why adding a source can raise the train–test divergence even as the sample count grows, and recommends selecting sources by a domain-classifier divergence score rather than by size. It underwrites notebook 08: the primary readout must stay on the reference partition of the main table, because performance measured on the added source itself cannot detect the degradation the paper documents. Notebook 08 implements the label-free Score X variant, which the paper reports as within 0.001 of the joint Score XY — that equivalence is what makes the criterion usable on a 46-label source.
- [`Ye et al. (2024) Data Mixing Laws`](step01/reference/Data%20Mixing%20Laws.pdf) — ICML 2024. Gives the empirical form `L_i(r) = c_i + k_i · exp(Σ_j t_ij · r_j)` that notebook 09 fits to validation MSE against supplementary share. A negative `t_ij` means the source helps the target; a positive one means it conflicts. The paper's own caveats are carried into notebook 09: the fitted ranking depends on model size and training length, so a share found here is not portable to another model.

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

4. Start Jupyter from the repository root.

   ```bash
   jupyter lab
   ```

5. In `step02/03-Data Audit and Supplement Assessment.ipynb`, run all cells from top to bottom. This is a read-only audit of SMILES validity, canonical structure overlap, label comparability and source shift; it writes no artifacts.
6. In `step03/04-Classical Baseline-Train_Only.ipynb`, run all cells from top to bottom. This creates `step01/baseline_artifacts/`.
7. In `step03/05-Test Prediction.ipynb`, run all cells from top to bottom to load the frozen models and write test predictions.
8. In `step01/06-Cross-Source Consistency Analysis.ipynb`, run all cells from top to bottom to reproduce the cross-source consistency analysis; it reads the frozen artifacts from step 6 and writes `step01/cross_source_artifacts/`.
9. In `step01/07-Split-Strategy-Comparison.ipynb`, run all cells from top to bottom to reproduce the split comparison; it writes `step01/split_artifacts/`. This notebook needs `umap-learn` and about 12 minutes on 8 cores. The scaffold and cluster groupings are recomputed rather than read from disk, so it has no dependency on steps 6 to 8 beyond the training table.
10. In `step04/08-Data-Addition-Experiment.ipynb`, run all cells from top to bottom to reproduce the data-addition experiment; it reads `step01/split_artifacts/split_indices.npz` from step 9 and writes `step01/addition_artifacts/`. It needs about 23 minutes on 8 cores, most of it in the threshold sweep in section 7.
11. In `step04/09-Reweighting-Experiment.ipynb`, run all cells from top to bottom to reproduce the reweighting experiment; it reads `step01/split_artifacts/split_indices.npz` and `step01/split_artifacts/umap_cluster_id.npy` from step 9 and writes `step01/reweight_artifacts/`. It needs about 38 minutes on 8 cores, most of it in the 20-round grid. The rounds and seeds are fixed in the notebook, so the run is deterministic apart from forest randomness.

Notebooks 01 and 02 resolve data relative to the repository root; notebook 03 resolves it through an explicit `step01` directory. Notebooks 04 through 09 resolve data and artifacts through an explicit `step01` directory, so they can be run from any working directory without copying the competition files.

## Planned Work

1. ~~Validate SMILES parsing and compare raw versus canonical structures.~~ Done in notebooks 03 and 06.
2. ~~Quantify missingness patterns and conflicts across targets and supplementary sources.~~ Done in notebooks 03 and 06.
3. Verify the dataset 1 legacy simulation metadata and the canonical-key mapping, then decide whether the 129 novel structures may be converted into training labels (see the conversion log, §6).
4. Add block rotation to the grouped splits so that each grouped column carries a mean and a standard deviation, and the ordering of scaffold, cluster and umap can be tested rather than assumed.
5. Introduce one neural baseline without making model complexity the main contribution.
6. ~~Run controlled experiments in which only the data version changes.~~ Done in notebooks 08 and 09.
7. Re-test the dataset 3 far-cluster result on a second scaffold partition before treating the gate failure as a property of the source rather than of this split.
8. Evaluate whether apparent score gains are scientifically defensible.

## Scope and Non-Claims

This repository demonstrates data understanding, auditing, and an initial internally validated baseline. It does not claim predictive success on unseen chemical data. In particular:

- No competition leaderboard result is reported.
- Internal validation metrics are not external-test performance.
- The baseline R2 values are random-split results. Notebook 07 measures the inflation and finds it to be 0.52 to 0.69 in R2, so those values should not be read as estimates of generalization.
- The three-row public test table is used only to verify the prediction workflow, not to estimate generalization.
- The repository is a work in progress, not a complete thesis contribution.
- The project does not yet establish which preprocessing choices improve real chemical predictions.

## AI Use

Generative AI was used as an assistant for drafting, code review, documentation, and reproducibility checks. The author remains responsible for verifying data provenance, calculations, interpretations, and all submitted work. Full disclosure is provided in [`AI_USE_DECLARATION.md`](AI_USE_DECLARATION.md).

## Author

**Cai Xiaocheng**  
GitHub: [CaiXiaocheng-Stephy](https://github.com/CaiXiaocheng-Stephy)

