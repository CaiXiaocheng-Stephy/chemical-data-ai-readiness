# Chemical Data AI Readiness

An applied data-science project investigating how chemical data quality, traceability, missingness, and preprocessing choices affect the reliability of downstream machine-learning predictions.

> **Project status:** Work is concentrated in Step 01 of the four-step plan: dataset understanding, a supplementary-data audit, a fixed classical baseline with internal validation, and three controlled data experiments. The neural baseline and the short memo are outstanding. No model comparison, competition score, or external-generalization claim is made.

> **Notebook 12 revision executed (24 December 2026).** With 20 weight updates learned on a held-out inner signal fold, none of the four adaptive rules reaches +2σ on FFV / Tg / Tc; only the fixed notebook 09 recipe (d4 share 0.75) reaches +2.23σ on FFV (R² 0.5573). [Protocol, acceptance table and earlier results](#reweighting-rule-comparison-signal--evaluation-split).
>
> **Update (23 December 2026):** Step 01 now includes the supervisor's first requested feedback-loop method (notebook 11, DoReMi / Boosting adaptive reweighting), alongside the reweighting experiment (notebook 09) and the executed proposer comparison (notebook 10), all on the frozen scaffold partition. Notebook 11 updates four source weights and 14 cluster weights from measured validation errors over 20 rounds. The block weights track hard clusters (`r = 0.867`), but the source weights move against the earlier findings — `d3` rises to 1.501 and `d4` falls to 0.401 — and no source-fed target improves beyond the two-spread bar; the only large significant deltas are on the two control targets with no supplementary source (`Density` +0.106 R2, `Rg` −0.068 R2). Notebook 09 sweeps the share of each supplementary source and fits the exponential loss law: dataset 4 still improves `FFV` at share 0.75 (**+0.231 R2**, no floor reached), dataset 1 has a narrow low-share benefit for `Tc` that reverses at higher shares, and dataset 3 is negative as a whole but its 18 far-cluster rows beat the baseline by 4.58 seed spreads, falsifying the consistency gate for this split. Notebook 10 compares an offline LLM proposer against random search and a minimal TPE at the same 12-recipe budget, with a fair prior-sharing control (`Random+prior`, `TPE+prior`) drawing from the same 12 audit-derived recipes; all three shared-prior arms tie at the best objective, so no LLM-specific advantage is established on this fold. The second scaffold replication failed 3 of 4 pre-registered checks (best objective 0.679 for LLM vs 0.028 for Random+prior and 0.518 for no-prior Random), so the fold-1 ordering is **not** carried into the report; see Section 10 of notebook 10.
>
> **Update (17 December 2026):** Step 01 now includes a data-addition experiment (notebook 08) that puts the supplementary sources to a controlled test on the frozen scaffold partition. Of the three sources capable of feeding a target, one is adopted (dataset 4 → `FFV`, **+0.187 R2**), and two are rejected (dataset 3 → `Tg`, **−0.019**; dataset 1 → `Tc`, **−0.002**). The rejection is predicted before any model is fitted by a label-free domain-classifier divergence, so the selection rule transfers to the next source.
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

## Research Roadmap

The four steps below are the supervisor's definition of the project. They are recorded verbatim in Chinese so that the scope and sequence stay unambiguous; the English status mapping is in the next section.

**第一步，练习 Open Polymer Challenge（约 6 至 8 周，可与课程并行）**：读懂五个性质的含义、缺失模式、SMILES 表示和训练/测试划分；用经典模型（如梯度提升或随机森林）加一个简单深度学习基线完成多任务预测，并记录可复核的误差；做数据审计，包括重复与规范化、单位与表示不一致、标签缺失、来源或分布偏移；再做第一组受控对比，只改变数据处理（例如 SMILES 规范化、缺失标签处理、异常值规则），模型族保持不变，观察预测如何变化；最后写一份 5 至 8 页的短备忘录，说明发现了哪些数据问题、哪些处理提高了分数、哪些处理可能有害。

**第二步，定义 AI 就绪性与"损害判断"的操作标准（约 4 至 6 周）**：给出适合本课题的质量维度，例如完整性、一致性、来源与实验条件可追溯、单位与条件是否可比、变换是否可复现、是否存在泄漏；预先列出允许的整理与变换操作，以及明确不做的操作；把"损害科学判断"写成可检查的标准，而不是事后解释，例如把不同测量或模拟条件的样本当成同分布、用测试信息做清洗、删除看似异常但化学上合理的点，或为了分数而混合不可比的来源。

**第三步，在实验或文献化学数据上量化影响（约 4 至 5 个月）**：在完成第一步后选定一套公开的实验或文献提取数据集，选择标准是有来源或实验条件差异、体量适合硕士工作、下游预测任务清楚。Open Polymer 数据可作为方法对照，但不作为唯一数据。在同一划分、同一模型族下，只改变数据版本（原始、按规则清洗、不同特征变换），比较预测误差、校准和在来源或条件偏移下的稳定性。模型保持克制，经典机器学习加一个简单深度学习模型即可，不追新架构。报告需要同时给出结果和解释：哪类清洗有效，哪类变换只抬分数却可能伤害判断。

**第四步，写作成稿与交付（约 2 至 3 个月）**。

## Current Progress

| Supervisor's step | Status | Evidence in this repository |
|---|---|---|
| Step 01 — Open Polymer Challenge: five properties, missingness, SMILES, splits; classical + simple deep-learning baseline; data audit; first controlled data-processing contrast; 5–8 page memo (6–8 weeks) | **In progress** | Notebooks 01–14, `src/polymer_common.py`, `docs/dataset1-conversion-log.md`; 5-fold scaffold CV complete (13–14); neural baseline and memo outstanding |
| Step 02 — Operational criteria for AI readiness and harm to scientific judgment (4–6 weeks) | Not yet started | `Scope and Non-Claims` below is a draft, not the specified ex-ante standard |
| Step 03 — Quantify impact on an experimental or literature dataset (4–5 months) | Not yet started | Open Polymer is the method control, not the sole dataset |
| Step 04 — Write-up and delivery (2–3 months) | Not yet started | — |

Supporting results already completed inside Step 01: cross-source consistency (notebook 06), split-strategy comparison (notebook 07), data-addition experiment (notebook 08, single fold), share/reweighting experiments (notebooks 09–12, single fold), 5-fold scaffold data-addition and coverage analysis (notebooks 13–14, primary multi-fold readout), and the dataset 1 conversion log (integration on hold). The online LLM and reweighting extensions are paused per supervisor instruction.

## Step 01 Notebooks

| Notebook | Purpose |
|---|---|
| [`01-Dataset Overview.ipynb`](step01/01-Dataset%20Overview.ipynb) | Schema inspection, missingness, duplicate checks, descriptive statistics, and target distributions |
| [`02-Classical Baseline.ipynb`](step01/02-Classical%20Baseline.ipynb) | SMILES-to-Morgan-fingerprint preparation and target-specific sample availability |
| [`03-Data Audit and Supplement Assessment.ipynb`](step01/03-Data%20Audit%20and%20Supplement%20Assessment.ipynb) | Updated supplementary dataset audit covering RDKit SMILES validation, canonical structure overlap, new-structure counts, chemical-space comparison, source shift, and potential unit inconsistencies |
| [`04-Classical Baseline-Train_Only.ipynb`](step01/04-Classical%20Baseline-Train_Only.ipynb) | Per-target Morgan-fingerprint features and random-forest models using a fixed 80/20 internal validation split |
| [`05-Test Prediction.ipynb`](step01/05-Test%20Prediction.ipynb) | Loads the frozen models from notebook 04 and generates predictions for the three unlabeled test rows |
| [`06-Cross-Source Consistency Analysis.ipynb`](step01/06-Cross-Source%20Consistency%20Analysis.ipynb) | Quantifies cross-source consistency between train and the supplement datasets using duplicate-measurement Δ analysis and frozen-model probes (inference only) |
| [`07-Split-Strategy-Comparison.ipynb`](step01/07-Split-Strategy-Comparison.ipynb) | Compares random, scaffold, Butina-cluster and UMAP splits under an identical model and metric to quantify how much each partition changes validation R2 |
| [`08-Data-Addition-Experiment.ipynb`](step01/08-Data-Addition-Experiment.ipynb) | Holds the notebook 07 scaffold partition fixed and adds supplementary rows one source at a time, to measure whether more data of the same property helps or hurts on the main-table validation fold |
| [`09-Reweighting-Experiment.ipynb`](step01/09-Reweighting-Experiment.ipynb) | Holds the notebook 07 scaffold partition fixed and sweeps the share of each supplementary source, fits the exponential loss law, and tests the consistency gate set by notebook 06 |
| [`10-Proposer-Comparison.ipynb`](step01/10-Proposer-Comparison.ipynb) | Compares an offline LLM proposer, fixed-seed random search and a minimal TPE search on the same 12-recipe budget, plus two fair prior-sharing arms (`Random+prior`, `TPE+prior`) that receive the same 12 audit-derived recipes; validation RMSE on the frozen scaffold fold as objective |
| [`11-DoReMi-Reweighting.ipynb`](step01/11-DoReMi-Reweighting.ipynb) | Implements the error-driven feedback loop: four source weights (`train`, `d1`, `d3`, `d4`) and 14 cluster weights are updated from measured validation errors over 20 rounds, with 5-seed formal evaluation at rounds 0 and 20 |
| [`12-Reweighting-Rule-Comparison.ipynb`](step01/12-Reweighting-Rule-Comparison.ipynb) | Compares four source-weight update rules over 20 updates, with the union of all five outer validation sets excluded from proxy fitting and a scaffold-grouped inner signal holdout (signals), the frozen outer validation fold for formal 5-seed reporting only, uniform `eta = 0.5`, block weights fixed at 1, plus the notebook 09 fixed recipe as baseline |
| [`13-Multifold-Data-Addition.ipynb`](step01/13-Multifold-Data-Addition.ipynb) | Repeats the notebook 08 addition experiment on the single saved 5-fold scaffold partition (14 blocks, each validating exactly once, 5 forest seeds per fold); outputs per-fold and summary tables with ΔR², ΔRMSE, sigma multiples and positive-gain fold counts |
| [`14-Coverage-Analysis.ipynb`](step01/14-Coverage-Analysis.ipynb) | Computes per-fold coverage (validation FFV rows to dataset 4 max Tanimoto) and fold-retrained 06 probe ratios, with scatter plots and correlations against FFV ΔR² |

Notebooks 07–12 are the frozen single-fold record: a header note in each points to notebooks 13–14 for the primary multi-fold conclusion, and every previously reported number remains reproducible without re-running them. Shared split, feature, leakage-guard and evaluation code now lives in [`src/polymer_common.py`](src/polymer_common.py), which notebooks 13–14 and the later deep-learning baseline call.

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

| Target | R2 random | R2 scaffold | R2 cluster | R2 umap | Drop vs scaffold | Worst-case drop |
|---|---:|---:|---:|---:|---:|---:|
| `Tg` | 0.603 | 0.181 | 0.587 | 0.088 | 0.422 | 0.52 |
| `FFV` | 0.708 | 0.336 | 0.171 | 0.591 | 0.372 | 0.54 |
| `Tc` | 0.710 | 0.606 | 0.077 | 0.023 | 0.103 | 0.69 |
| `Density` | 0.674 | 0.305 | 0.098 | 0.277 | 0.369 | 0.58 |
| `Rg` | 0.677 | 0.638 | 0.343 | 0.071 | 0.040 | 0.61 |

Two conventions are kept separate, because they answer different questions. **Drop vs scaffold** is the
scaffold-partition correction used by the three-partition comparison in the roadmap; it ranges from 0.040
to 0.422. **Worst-case drop** is the largest R2 drop from `random` across all three grouped columns, which
falls on cluster or umap for most targets; it ranges from 0.52 to 0.69. The older text called the second
number simply "inflation". Reporting only that number would overstate the scaffold-specific correction, so
both columns are now shown.

The mechanism is visible before any model is fitted. For each validation molecule, the largest Tanimoto similarity to any training molecule has a 95th percentile of **1.000** under the random split, meaning at least 5% of the validation set has an exact structural duplicate in training. The same statistic is 0.772 for scaffold, 0.617 for cluster and 0.752 for umap.

Three findings follow, and the third is a limitation rather than a result.

1. **Every grouped column scores lower than `random` on every target.** All fifteen delta values are negative. The correction is a property of the partition, not of the model. Against scaffold specifically the drop is 0.040 to 0.422; against the worst grouped column it is 0.52 to 0.69.
2. **Scaffold separation works on this data but does not rank above the other regroupings.** The scaffold p95 sits 0.228 below random, well past the reporting threshold, so the scaffold column is a genuine structure split. It sits only 0.020 above umap, which is too close to support the claim that one is stricter than the other.
3. **The ordering of the three regroupings is not reportable yet.** Each grouped column is a single run, and block sizes span 301 to 1,359 molecules, so a different choice of validation blocks moves R2 by more than the difference between strategies. Cluster is the worst split for `Tc` (0.077 against 0.606 for scaffold) and the best for `Tg` (0.587 against 0.181). Block rotation, five folds per grouping, is the next change and will attach error bars to these columns.

Scaffold degeneracy was 0.3% (22 rows with three or fewer heavy atoms or an empty Murcko scaffold); those rows are kept as unique singleton groups so they cannot leak across the split. The largest Butina cluster holds 2.5% of the data and the largest UMAP cluster 17.0%. All twenty target-split cells pass the 50-row minimum validation requirement, with validation sets of 102 to 1,405 rows.

![Validation R2 by target and split strategy](figures/split-r2-comparison.png)

Notebook 07 is the first result in this repository that changes the interpretation of an earlier one: the baseline numbers in the section above should be read as the random-split case, not as an estimate of generalization.

## Data-Addition Experiment (single fold, appendix)

> **Single-fold record.** This section reproduces notebook 08 on the frozen notebook 07 scaffold fold.
> The primary multi-fold readout is in [Multifold Data Addition and Coverage](#multifold-data-addition-and-coverage-notebooks-1314) below;
> the single-fold conclusion "dataset 4 is adopted" is conditional on that validation region.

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

## Multifold Data Addition and Coverage (notebooks 13–14)

The second-scaffold replication of notebook 10 showed that whether dataset 4 helps FFV depends on which validation region is held out. The primary data-addition readout therefore moves to a **5-fold scaffold CV**, with one saved partition read by all downstream experiments:

- `step01/multifold_artifacts/scaffold_5fold_indices.npz` — the 14 scaffold blocks from notebook 07 distributed 3/3/3/3/2 across 5 folds, so **each block validates exactly once** and every one of the 7,973 rows validates exactly once. Fold validation shares are 19.7–20.6%, and FFV p95 train–validation Tanimoto is 0.715–0.807 (single-fold scaffold: 0.772).
- Sparse targets still yield small validation label counts in some folds (e.g. `Tc` 20, `Density` 26, `Rg` 26 in fold 1), reported as-is in `multifold_partition_diagnostics.csv`; the `MIN_VAL_N = 50` rule from notebook 07 is not enforced here so that "each block validates exactly once" is preserved.
- All experiments call `src/polymer_common.py` for features, split loading, leakage guards and 5-seed random-forest evaluation. Split, feature and evaluation code is not copied between notebooks.

### Per-source summary across 5 folds (5 forest seeds per fold)

`delta_R2` / `delta_RMSE` are means over the 5 folds against that fold's `train` baseline; `pos folds` counts folds with a positive gain; `sigma_mult` divides the mean delta by the mean 5-seed baseline standard deviation (R² for `sigma_mult_R2`, RMSE for `sigma_mult_RMSE`, positive = improvement). Full per-fold rows are in `multifold_fold_table.csv`.

| Target | Version | ΔR² mean ± std | ΔR² > 0 folds | ΔRMSE mean | sigma_mult_R2 | sigma_mult_RMSE |
|---|---|---:|---:|---:|---:|---:|
| `FFV` | + d4 | **+0.0962 ± 0.0825** | 4/5 | −0.001657 | **6.99** | 7.83 |
| `FFV` | + d1+d4 | +0.0962 ± 0.0825 | 4/5 | −0.001657 | 6.99 | 7.83 |
| `Tg` | + d3 (all) | +0.0242 ± 0.0547 | 3/5 | −2.4706 | 1.80 | 2.99 |
| `Tg` | + d3 (filtered) | +0.0041 ± 0.0088 | 4/5 | −0.4091 | 0.31 | 0.50 |
| `Tc` | + d1 | +0.0117 ± 0.1085 | 2/5 | −0.000823 | 1.09 | 1.26 |

`+d1+d4` reproduces `+d4` to 1e-14 (d1 carries `Tc` only), as a determinism control. The single-fold 08 result for d4 (+0.1865 R²) is an upper-end fold, not a stable average; the 5-fold mean is about half that size and one fold is negative.

### Coverage and per-fold probe ratios

For each fold, coverage is the mean over FFV-labelled validation rows of the maximum Tanimoto similarity to the full `d4` source table; the admitted-only version after the leakage guard is nearly identical (`multifold_coverage_fold_table.csv`). Notebook 06's probe ratio is recomputed per fold by fitting a train-only random forest on that fold's training rows and dividing source probe MAE by that fold's train-internal validation MAE — so these ratios are **not** notebook 06's frozen-model constants (0.829 / 1.319 / 0.969).

| Fold | Coverage (val→d4) | probe ratio d4 | probe ratio d1 | probe ratio d3 | FFV ΔR² (+d4) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5152 | 0.7190 | 0.7400 | 1.0121 | +0.1363 |
| 2 | 0.5000 | 0.6344 | 0.6713 | 1.2382 | +0.1985 |
| 3 | **0.3702** | **0.4148** | 0.9570 | 1.0577 | **−0.0163** |
| 4 | 0.5245 | 0.6175 | 0.4566 | 0.6387 | +0.1479 |
| 5 | 0.4798 | 0.6029 | 0.8242 | 1.0403 | +0.0148 |

Correlation with FFV ΔR² (n = 5, descriptive only): coverage Pearson r = **0.786** (Spearman ρ = 0.700, p = 0.115), d4 probe ratio Pearson r = **0.723** (ρ = 0.700, p = 0.168). Fold 3 is the lowest-coverage fold and the only one where adding d4 hurts FFV, consistent with the supervisor's reading that d4's effect depends on where the validation region sits.

![Coverage and d4 probe ratio vs FFV delta R2](figures/multifold-coverage-vs-ffv.png)

**Reporting boundary.** The 5-fold partition scheme (14 blocks → 5 groups), the fold-retrained probe ratio and the relaxed `MIN_VAL_N` are the recommended defaults pending supervisor confirmation of the three questions sent on 2026-12-25. Notebooks 07–12 remain untouched as the single-fold record.

## Reweighting Experiment

Notebook 08 measured two shares per source: zero and one. Notebook 09 fills in the curve. The scaffold
partition from 07 and the leakage guard from 08 are read from disk unchanged; the only moving part is the
share of the supplementary source in the training bootstrap. Each round fits five forest seeds and the
fitted object is validation MSE, because the exponential loss law from Ye et al. (2024) is defined on loss
rather than R2.

The consistency gate from notebook 06 is applied before fitting: a source whose probe ratio exceeds 1.2 is
locked. Only dataset 3 is locked (1.319); dataset 1 (0.829) and dataset 4 (0.969) are free. The 20 rounds
are a fixed grid, not an adaptive search — the `Tg` seed spread is the same size as the dataset 3 effect,
so an adaptive search would follow noise.

| Source → target | Best round | Share | Δ R2 | In seed spreads |
|---|---|---:|---:|---:|
| Dataset 4 → `FFV` | whole source | 0.75 | **+0.2313** | +31.65 |
| Dataset 1 → `Tc` | whole source | 0.10 | +0.0109 | +3.82 |
| Dataset 3 → `Tg`, far clusters only | 18 rows | 0.101 | +0.0667 | +4.58 |
| Dataset 3 → `Tg`, whole source | 46 rows | 0.101 | −0.0160 | −1.07 |

Three results change the reading of notebook 08.

1. **Dataset 4 has not reached its floor.** R2 rises from 0.326 at zero share to 0.557 at 0.75, and the
   fitted exponential has its minimum at `r ≈ 0.9`, outside the tested range. Notebook 08's +0.187 at its
   0.132 share is not a ceiling; it is a point on a still-rising curve.
2. **Dataset 1 has a narrow low-share benefit.** At 0.10 it gains 3.82 seed spreads, at 0.20 it is flat,
   and at 0.324 and 0.50 it loses. Notebook 08 tested only the losing end. The fitted law calls the source
   harmful overall (`t = +3.61`), but that sign hides the low-share point, so both are reported.
3. **The consistency gate is falsified for this split.** The rule was written before the run: a locked
   source that beats the baseline by two seed spreads in any probe round means the gate is wrong. Dataset
   3's 18 far-cluster rows clear that bar at 4.58 spreads, raising `Tg` from 0.1659 to 0.2326 at the same
   share where all 46 rows lose. Its 28 near-cluster rows fall to 0.1227 — a 7.45-spread gap in RMSE
   between the two halves. This reverses notebook 08's row-level reading, where proximity filtering made
   the loss smaller. The two cuts are different (Tanimoto row-level versus UMAP block-level), so both can
   hold. Dataset 3 as a whole remains negative at every whole-source share tried; the cluster probe is a
   separate finding, not a reinstatement of the source.

| Source → target | Law fit r2 | Fitted `t` | Shape supported | Reading |
|---|---:|---:|---|---|
| Dataset 4 → `FFV` | 0.9443 | −16.87 | yes | Helps; minimum beyond the tested range |
| Dataset 1 → `Tc` | 0.7441 | +3.61 | no | Hurts overall; low-share point not represented |
| Dataset 3 → `Tg` | 0.867 | +0.168 | not testable | Only three whole-source points |

![Validation loss against supplementary share](figures/reweight-loss-vs-r.png)

Two limits apply. Sample weights upsample rows rather than enlarge the source, so a forest that memorises
repeated rows can move either way for reasons unrelated to the reference distribution. And the fitted `t`
describes this split and this model, not a property of the source — Ye et al. report that mixture rankings
change with model size and training length. Section 10 of notebook 10 repeats the recipe search on a second,
non-overlapping scaffold partition and finds that the fold-1 `d4 -> FFV` gain does not transfer (best fold-2
objective +0.679 spreads), so the fitted `t` describes fold 1 only.

![Supplementary rows per cluster and target](figures/reweight-cells.png)

## Proposer Comparison

Notebook 10 asks a different question from notebooks 08 and 09: given a fixed budget of **12 data recipes**,
does a rule carrying prior audit findings find better ones than generic search? The search space is the
source / share / filter grid already measured (8,232 recipes), the model is the same random forest on the
frozen scaffold fold, and the objective is the mean validation RMSE drop across `Tg`, `Tc` and `FFV`, in
units of each target's own seed standard deviation. Every recipe costs five forest seeds.

The fair prior-sharing control gives `Random+prior` and `TPE+prior` the **exact same 12 audit-derived
recipes** as `LLM`, stripped of reasons and order. `Random+prior` draws uniformly from that set; `TPE+prior`
runs the same good/bad KDE ratio with its candidates restricted to that set. `Random` and `TPE` keep the
full 8,232-recipe space with no prior. TPE is an in-notebook Parzen-estimator implementation, so the
notebook needs neither an API key nor `optuna`.

| Proposer | Prior | Best objective | Mean objective | Best step | Best-recipe mean R2 |
|---|---|---:|---:|---:|---:|
| LLM (offline) | shared | 9.625 | 3.404 | 1 | 0.557 |
| Random+prior | shared | 9.625 | 3.651 | 3 | 0.557 |
| TPE+prior | shared | 9.625 | 0.855 | 3 | 0.557 |
| Random | none | 9.625 | 2.010 | 6 | 0.557 |
| TPE | none | 6.589 | 1.136 | 6 | 0.411 |

Three cautions govern the reading:

1. **No LLM-specific advantage on fold 1.** All three `prior=shared` arms tie at the best objective
   (9.625, `FFV <- d4 @0.75`) and best-recipe mean R2 (0.557); `Random+prior` even has the highest mean
   objective (3.651 vs LLM 3.404). The LLM's step-1 hit and higher mean than the no-prior arms are
   attributable to *having the audit prior*, not to LLM ordering. Sharing the prior also lifts `TPE+prior`
   from 6.589 to 9.625 best objective, so candidate pool dominates selection rule at this budget — **on fold 1 only**.
2. **TPE collapsed to the all-off recipe in 8 of 12 rounds** in the no-prior arm. With nine encoded
   dimensions, most constant at any step, and too few observations, the good/bad KDE ratio favours the
   safest point (`objective = 0`). This is a property of this minimal implementation and a 12-round budget,
   not a general verdict on TPE.
3. **The second scaffold replication fails; no ranking enters the report.** Section 10 builds a second
   scaffold fold from the same 14 blocks with all fold-1 validation blocks excluded (zero row overlap on all
   five targets, 82–1,125 labelled validation rows, p95 train-val Tanimoto 0.689–0.741, fresh 5-seed
   `r = 0` baselines), then reruns the same five arms with the same 12 recipes, budget and seeds.

### Second scaffold replication (notebook 10, Section 10)

| Proposer | Prior | Fold 1 best | Fold 1 mean | Fold 2 best | Fold 2 mean |
|---|---|---:|---:|---:|---:|
| LLM (offline) | shared | 9.625 | 3.404 | **0.679** | -0.856 |
| Random+prior | shared | 9.625 | 3.651 | 0.028 | -1.149 |
| TPE+prior | shared | 9.625 | 0.855 | 0.456 | -1.044 |
| Random | none | 9.625 | 2.010 | 0.518 | -0.649 |
| TPE | none | 6.589 | 1.136 | 0.000 | -1.953 |

Four checks were fixed before running the second fold: (1) a shared-prior arm finds `FFV <- d4` at the top
share; (2) the three shared-prior arms tie at best objective; (3) `Random+prior` mean >= `LLM` mean;
(4) all three shared-prior arms beat no-prior `TPE`. Fold 1 passes 4/4; fold 2 passes **1/4** (only check 4).
`FFV <- d4 @0.75` is no longer the best recipe for any arm; the best objective on fold 2 is +0.679 spreads
(`LLM` step 3, `FFV <- d4 @0.30`), below the two-spread reporting bar. Per the supervisor's rule, neither
"the advantage comes from the audit prior rather than an LLM" nor "d4 -> FFV is a robust gain" is reported
as a replicated conclusion; both are fold-1-only observations, and the fold-1 mixture-law fit in notebook 09
(`t = -16.872`, no floor at share 0.75) is likewise fold-specific. Evidence:
`step01/proposer_artifacts/second_scaffold_diagnostics.csv`, `replication_checks.csv`,
`two_fold_comparison.csv`, `proposer_summary_fold2.csv`.

![Objective by proposal step](figures/proposer-budget-curves.png)

![Two-fold best-so-far curves](figures/proposer-second-split.png)

## DoReMi / Boosting Adaptive Reweighting

Notebook 11 implements the first method named in the supervisor's follow-up: **train with the current source
weights, measure validation error per source and per scaffold cluster, and upweight the worse ones next round**.
Unlike notebooks 08–10, all four sources (`train`, `d1`, `d3`, `d4`) carry one shared weight vector, with a
second weight vector over the 14 UMAP blocks from notebook 07. The update is
`w <- clip(w * exp(eta * (e_norm - 1)), 0.25, 4)` then renormalised, with `eta = 0.5` and `e_norm` the
source's or block's validation RMSE divided by its round-0 value. The proxy uses one forest seed per target
per round; rounds 0 and 20 are evaluated on five seeds.

| target | R2 round 0 | R2 round 20 | delta R2 | delta in seed spreads |
|---|---:|---:|---:|---:|
| Tg | 0.1531 | 0.1699 | +0.0168 | +1.81 |
| FFV | 0.5129 | 0.4948 | -0.0181 | -0.90 |
| Tc | 0.5941 | 0.5945 | +0.0004 | +0.04 |
| Density (control) | 0.2842 | 0.3899 | **+0.1057** | **+5.41** |
| Rg (control) | 0.6496 | 0.5815 | **-0.0681** | **-4.15** |

Three findings govern the reading:

1. **The source weights moved against the measured evidence.** Final weights are `train` 1.123, `d1` 0.975,
   `d3` 1.501, `d4` 0.401. Notebooks 08 and 09 established `d4 -> FFV` as the strong gain (+0.187 / +0.231 R2)
   and `d3 -> Tg` as harmful. A hard-example criterion rewards `d3` because its rows are genuinely hard to
   predict on the main-table fold, and suppresses `d4` because its rows are easy. No source-fed target clears
   the two-spread bar; `FFV` loses 0.018 R2 as `d4` is downweighted. The proxy objective bottoms out at round
   11 (0.9166 vs 0.9193 at round 0) and degrades to 0.9480 by round 19.
2. **The block weights behaved as designed.** `corr(round-0 block error, final block weight) = 0.867` across
   the 12 blocks with enough validation rows (weights span 0.248–1.622). The loop does concentrate on hard
   clusters; the failure is in the source-level signal, not the update mechanics.
3. **The only large significant shifts landed on the controls.** `Density` and `Rg` have no supplementary
   source, so their +0.106 and −0.068 R2 changes come purely from block reweighting of the main table. Row
   reweighting is a real intervention on this dataset — larger than the source-mixing effects in 08 — and its
   sign is not predictable in advance. This is why the source-fed deltas must be read against the controls.

The result is a negative control for hard-example reweighting on this data, not a claim that adaptive
reweighting cannot work. Method lineage and the DoGE contrast are recorded in notebook 11, section 3. One
split, one model family, one `eta` pair and one proxy seed; no reference-model subtraction as in DoReMi.

![Final source and block weights](figures/dorami-weights.png)

## Reweighting Rule Comparison (signal / evaluation split)

Notebook 12 fixes all block weights at 1 and compares four source rules with eta = 0.5. To learn
shared weights, it excludes the union of all five outer validation sets by canonical SMILES and
Murcko scaffold from both proxy fitting and signal calculation. It reserves approximately 25% of
eligible scaffold groups for signals; row fractions vary by target. The trajectory includes the
initial state and 20 updates. Once weights are frozen, each target uses its full original training
fold and the notebook 09 outer guard for the five-seed evaluation. The FFV fixed recipe assigns
75% of total sample weight to d4 on the same rows as the four rules.

Acceptance table (`step01/reweight_rule_artifacts/updates20/rule_acceptance.csv`): each cell gives
ΔR² and ΔR² divided by the round-0 population standard deviation across five forest seeds. The 2σ
threshold is descriptive. The fixed recipe applies only to FFV.

| Rule | Tg | FFV | Tc | FFV R² | w_d1 | w_d3 | w_d4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e_ratio` | −0.0014 (−0.15σ) | +0.0134 (+0.67σ) | −0.0080 (−0.83σ) | 0.5263 | 1.445 | 0.693 | 0.925 |
| `excess_loss` | −0.0056 (−0.60σ) | −0.0155 (−0.78σ) | −0.0039 (−0.40σ) | 0.4975 | 1.313 | 0.895 | 0.896 |
| `marginal_gain` | +0.0088 (+0.94σ) | +0.0035 (+0.17σ) | −0.0017 (−0.18σ) | 0.5164 | 0.704 | 1.393 | 0.938 |
| `gradient_align` | +0.0035 (+0.37σ) | −0.0023 (−0.12σ) | −0.0047 (−0.49σ) | 0.5106 | 0.568 | 1.965 | 0.681 |
| `09_fixed_r0.75` | — | **+0.0444 (+2.23σ)** | — | **0.5573** | — | — | — |

No adaptive rule reaches +2σ on any of FFV / Tg / Tc, and none keeps d4 while suppressing d3.
`marginal_gain` suppresses d1 (0.704) rather than d3 (1.393); `gradient_align` raises d3 to 1.965
while lowering d4 to 0.681. The fixed 09 recipe remains the only >2σ FFV configuration.

![Source weight trajectories under four rules, 20 updates](figures/reweight-rule-weights-updates20.png)

### Earlier protocols (superseded)

The original same-fold marginal_gain result was directionally positive but below the threshold
(FFV R² 0.5513, +1.93σ, versus 0.5573 for the original 09 recipe). Both d1 and d3 fell to 0.211
while d4 rose to 3.368, so the result did not establish selective suppression of d3.
The old notebook 12 d4 weights were 0.955 for excess_loss and 0.342 for e_ratio.
Notebook 11 originally reported 0.401 for e_ratio.

The following earlier split run recorded states 0–19 (19 updates). Its CSV files remain in
`step01/reweight_rule_artifacts/` directly. These values predate the new protocol.

| Rule | Tg | FFV | Tc | w_d1 | w_d3 | w_d4 |
|---|---:|---:|---:|---:|---:|---:|
| `e_ratio` | +0.0020 (+0.21σ) | −0.0066 (−0.51σ) | +0.0029 (+0.33σ) | 0.731 | 1.363 | 1.068 |
| `excess_loss` | +0.0026 (+0.27σ) | −0.0210 (−1.64σ) | −0.0026 (−0.29σ) | 0.888 | 1.212 | 0.981 |
| `marginal_gain` | +0.0097 (+1.04σ) | −0.0296 (−2.31σ) | −0.0018 (−0.21σ) | 1.182 | 0.588 | 1.101 |
| `gradient_align` | +0.0085 (+0.91σ) | −0.0003 (−0.02σ) | +0.0100 (+1.14σ) | 0.482 | 1.966 | 0.869 |
| `09_fixed_r0.75` | — | +0.0299 (+2.33σ), R²=0.5358 | — | — | — | — |

In that earlier split run, marginal_gain raised d4 and lowered d3, but FFV fell by 2.31σ.
No adaptive rule reached +2σ. The fixed recipe used 845 d4 rows and reached 0.5358,
compared with 859 rows and 0.5573 in notebook 09. Several settings changed between runs,
so these comparisons cannot isolate the effect of a single change.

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
│   ├── dorami-weights.png
│   ├── proposer-budget-curves.png
│   ├── proposer-second-split.png
│   ├── multifold-coverage-vs-ffv.png
│   ├── reweight-cells.png
│   ├── reweight-loss-vs-r.png
│   ├── reweight-rule-weights-updates20.png
│   ├── split-r2-comparison.png
│   └── step01-target-availability.png
├── src/
│   ├── make_step01_figure.py
│   └── polymer_common.py
├── step01/
│   ├── 01-Dataset Overview.ipynb
│   ├── 02-Classical Baseline.ipynb
│   ├── 03-Data Audit and Supplement Assessment.ipynb
│   ├── 04-Classical Baseline-Train_Only.ipynb
│   ├── 05-Test Prediction.ipynb
│   ├── 06-Cross-Source Consistency Analysis.ipynb
│   ├── 07-Split-Strategy-Comparison.ipynb
│   ├── 08-Data-Addition-Experiment.ipynb
│   ├── 09-Reweighting-Experiment.ipynb
│   ├── 10-Proposer-Comparison.ipynb
│   ├── 11-DoReMi-Reweighting.ipynb
│   ├── 12-Reweighting-Rule-Comparison.ipynb
│   ├── 13-Multifold-Data-Addition.ipynb
│   ├── 14-Coverage-Analysis.ipynb
│   ├── multifold_artifacts/
│   │   ├── scaffold_5fold_indices.npz
│   │   ├── multifold_fold_table.csv
│   │   ├── multifold_summary_table.csv
│   │   ├── multifold_partition_diagnostics.csv
│   │   ├── multifold_leakage_diagnostics.csv
│   │   ├── multifold_guard_audit.csv
│   │   ├── multifold_runs_raw.csv
│   │   ├── multifold_notes.json
│   │   ├── multifold_coverage_fold_table.csv
│   │   └── multifold_coverage_correlation.csv
│   ├── reference/
│   │   ├── A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting.pdf
│   │   ├── Combining IC50 or Ki Values from Different Sources Is a Source of Significant Noise.pdf
│   │   ├── Data Mixing Laws.pdf
│   │   ├── Distributionally Robust Neural Networks for Group Shifts On the Importance of Regularization for Worst-Case Generalization.pdf
│   │   ├── DoGE：Domain Reweighting with Generalization Estimation.pdf
│   │   ├── DoReMi：Optimizing Data Mixtures Speeds Up Language.pdf
│   │   ├── Enhancing molecular property prediction.pdf
│   │   ├── Guo, Q., Hernandez-Hernandez, S., & Ballester, P. J. (2024). Scaffold Splits Overestimate Virtual Screening Performance..pdf
│   │   └── The Data Addition Dilemma.pdf
│   └── neurips-open-polymer-prediction-2025/
│       └── README.md
├── step02/
├── step03/
└── step04/
```

Empty future-stage directories are not tracked by Git until they contain work.

Notebook 04 creates `step01/baseline_artifacts/` locally, including the fitted model bundle and prediction tables. Notebook 06 creates `step01/cross_source_artifacts/` with the consistency tables. Notebook 07 creates `step01/split_artifacts/` with the comparison tables and the saved split indices. Notebook 08 creates `step01/addition_artifacts/` and reads the split indices written by 07. Notebook 09 creates `step01/reweight_artifacts/` and reads the split indices and cluster ids written by 07. Notebook 10 creates `step01/proposer_artifacts/` and reads the frozen `r = 0` baselines written by 09. Notebook 11 creates `step01/dorami_artifacts/` and reads the split indices and cluster ids written by 07. These seven directories are excluded from version control. By contrast, `step01/multifold_artifacts/` is tracked: it holds the single authoritative 5-fold partition (`scaffold_5fold_indices.npz`) and the per-fold/summary tables and coverage outputs that notebooks 13–14 and the later deep-learning baseline depend on.

Nine papers in `step01/reference/` are tracked. The scaffold-split study motivates notebook 07, the duplicate-measurement method is reused in notebook 06, the consistency framework underpins the dataset 1 conversion log, and the next two underpin notebooks 08–10. The last two underpin notebook 11, with the Boosting paper supplying the multiplicative-update lineage. Written summaries are stored alongside the notebooks:
- [`Guo et al. (2024) Scaffold Splits Overestimate Virtual Screening Performance-论文总结与复用方法.docx`](step01/Guo%20et%20al.%20(2024)%20Scaffold%20Splits%20Overestimate%20Virtual%20Screening%20Performance-%E8%AE%BA%E6%96%87%E6%80%BB%E7%BB%93%E4%B8%8E%E5%A4%8D%E7%94%A8%E6%96%B9%E6%B3%95.docx) — nine sections: literature context, core claim, experimental design, results, author conclusions, six reusable methods, five parts that do not transfer, next steps, references. The section on fingerprint width matters for notebook 07: the paper uses 256-bit fingerprints while this project uses 2,048 bits, so the leakage diagnostic here reports a lower maximum Tanimoto for the same structural overlap. A lower p95 is therefore not evidence of a cleaner split.
- The duplicate-measurement summary used by notebook 06 follows the same structure.
- [`Parrondo-Pizarro et al. (2025)`](step01/reference/Enhancing%20molecular%20property%20prediction.pdf) — *J. Cheminform.* 17:163, the data consistency assessment framework. Its operational rule is used throughout the conversion log: datasets spanning distinct chemical space with consistent shared-compound annotations reflect different sampling and can be merged, whereas datasets covering similar chemical space with systematically offset shared-compound annotations reflect different measurement conditions and must be modelled separately.
- [`Shen, Raji & Chen (2024)`](step01/reference/The%20Data%20Addition%20Dilemma.pdf) — *Proceedings of Machine Learning Research* 252:1–43 (MLHC). Formalises why adding a source can raise the train–test divergence even as the sample count grows, and recommends selecting sources by a domain-classifier divergence score rather than by size. It underwrites notebook 08: the primary readout must stay on the reference partition of the main table, because performance measured on the added source itself cannot detect the degradation the paper documents. Notebook 08 implements the label-free Score X variant, which the paper reports as within 0.001 of the joint Score XY — that equivalence is what makes the criterion usable on a 46-label source.
- [`Ye et al. (2024) Data Mixing Laws`](step01/reference/Data%20Mixing%20Laws.pdf) — ICML 2024. Gives the empirical form `L_i(r) = c_i + k_i · exp(Σ_j t_ij · r_j)` that notebook 09 fits to validation MSE against supplementary share. A negative `t_ij` means the source helps the target; a positive one means it conflicts. The paper's caveats are carried into notebooks 09 and 10: the fitted ranking depends on model size and training length, so a share found here is not portable to another model.
- [`Xie et al. (2023) DoReMi`](step01/reference/DoReMi%EF%BC%9AOptimizing%20Data%20Mixtures%20Speeds%20Up%20Language.pdf) — NeurIPS 2023, arXiv:2305.10429. Optimises domain mixtures by minimising worst-case excess loss over a reference model (`λ_t[i] = max{ℓ_θ − ℓ_ref, 0}`), updating `α ← (1−c)·normalize(α·exp(ηλ)) + c·u` and returning the trajectory average; built on [Group DRO (Sagawa et al., ICLR 2020)](https://openreview.net/forum?id=ryxguJrVus) and the same multiplicative lineage as [Boosting (Freund & Schapire, *JCSS* 55:119–139, 1997)](step01/reference/A%20Decision-Theoretic%20Generalization%20of%20On-Line%20Learning%20and%20an%20Application%20to%20Boosting.pdf) (tracked locally). Notebook 11 adapts the multiplicative rule to source and cluster weights on a random forest, using validation RMSE normalised by its round-0 value instead of excess loss against a reference model. That places it closer to the paper's "hardest" ablation (Table 7: 0/22 domains improved), consistent with notebook 11's negative result. The Group DRO paper ([Sagawa et al., ICLR 2020](step01/reference/Distributionally%20Robust%20Neural%20Networks%20for%20Group%20Shifts%20On%20the%20Importance%20of%20Regularization%20for%20Worst-Case%20Generalization.pdf)) is also tracked; its per-group worst-case objective is the alternative to notebook 11's mean normalised RMSE.
- [`Fan, Pagliardini & Jaggi (2023) DoGE`](step01/reference/DoGE%EF%BC%9ADomain%20Reweighting%20with%20Generalization%20Estimation.pdf) — arXiv:2310.15393. Upweights domains by gradient alignment with the target rather than by error, i.e. helpful domains instead of hard ones. It is the deliberate contrast to notebook 11: the hard-example rule upweighted the harmful `d3` source and downweighted the helpful `d4` source, exactly the failure mode gradient alignment avoids.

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
8. In `07-Split-Strategy-Comparison.ipynb`, run all cells from top to bottom to reproduce the split comparison; it writes `split_artifacts/`. This notebook needs `umap-learn` and about 12 minutes on 8 cores. The scaffold and cluster groupings are recomputed rather than read from disk, so it has no dependency on steps 5 to 7 beyond the training table.
9. In `08-Data-Addition-Experiment.ipynb`, run all cells from top to bottom to reproduce the data-addition experiment; it reads `split_artifacts/split_indices.npz` from step 8 and writes `addition_artifacts/`. It needs about 23 minutes on 8 cores, most of it in the threshold sweep in section 7.
10. In `09-Reweighting-Experiment.ipynb`, run all cells from top to bottom to reproduce the reweighting experiment; it reads `split_artifacts/split_indices.npz` and `split_artifacts/umap_cluster_id.npy` from step 9 and writes `reweight_artifacts/`. It needs about 38 minutes on 8 cores for 20 rounds × 5 forest seeds, most of it in the FFV share grid.
11. In `10-Proposer-Comparison.ipynb`, run all cells from top to bottom to reproduce the five-arm proposer comparison (LLM / Random+prior / TPE+prior / Random / TPE) on fold 1 and its second-scaffold replication in Section 10; it reads `split_artifacts/split_indices.npz`, `split_artifacts/umap_cluster_id.npy` and the frozen `r = 0` baselines written by step 10, and writes `proposer_artifacts/` plus `figures/proposer-budget-curves.png` and `figures/proposer-second-split.png`. Section 10 rebuilds the 07 distance matrix and scaffold blocks, derives a non-overlapping second fold, refits its own 5-seed `r = 0` baselines and reruns the same five arms; allow roughly 60–70 minutes on 8 cores for both folds combined, with caching across repeated `(target, share, mode)` cells. No API key or optuna is required.
12. In `11-DoReMi-Reweighting.ipynb`, run all cells from top to bottom to reproduce the adaptive reweighting loop; it reads `split_artifacts/split_indices.npz` and `split_artifacts/umap_cluster_id.npy` from step 8 and writes `dorami_artifacts/` plus `figures/dorami-weights.png`. It needs about 31 minutes on 8 cores for 20 rounds of proxy fits plus 5-seed formal evaluations at rounds 0 and 20.
13. In `12-Reweighting-Rule-Comparison.ipynb`, run all cells from top to bottom to reproduce the four-rule comparison over 20 weight updates; it uses the frozen notebook 07 split, cluster IDs and baseline fingerprint configuration, excluding the union of all five outer validation sets from proxy fitting and signal calculation. It writes `step01/reweight_rule_artifacts/updates20/` and `figures/reweight-rule-weights-updates20.png`. It needs about 70 minutes on 8 cores.
14. The authoritative 5-fold partition is already committed at `step01/multifold_artifacts/scaffold_5fold_indices.npz`; to regenerate it deterministically from the 07 scaffold blocks, run in `step01`:
    ```python
    import sys; sys.path.insert(0, "../src")
    import polymer_common as pc
    ds = pc.load_dataset(with_distance=True, dist_cache=pc.SPLIT_DIR / "_jaccard_dist_cache.npy")
    pc.make_fold_artifact(ds, ds._dist)
    ```
    The distance matrix build plus block merge takes about 11 minutes on this machine.
15. In `13-Multifold-Data-Addition.ipynb`, run all cells to reproduce the 5-fold × 5-seed addition tables; it reads the saved partition and `src/polymer_common.py`, and writes `multifold_fold_table.csv`, `multifold_summary_table.csv` and diagnostics. Allow roughly 80–90 minutes on this machine for 250 random-forest fits (5 folds × 10 versions × 5 seeds).
16. In `14-Coverage-Analysis.ipynb`, run all cells to reproduce the coverage and per-fold probe tables, scatter plots and correlations; it reads the saved partition and `multifold_fold_table.csv`, and writes `multifold_coverage_fold_table.csv`, `multifold_coverage_correlation.csv` and `figures/multifold-coverage-vs-ffv.png` (~6 minutes).

The notebooks use the current `step01` working directory and do not depend on a machine-specific absolute path.

## Outstanding Work

Step 01:
1. Introduce one neural baseline on the same saved 5-fold scaffold partition, without making model complexity the main contribution.
2. Write the 5–8 page memo: which data problems were found, which processing raised scores, which processing may be harmful. Report the 5-fold results as the primary numbers and place single-fold results in the appendix.
3. Verify the dataset 1 legacy simulation metadata and the canonical-key mapping before deciding whether the 129 novel structures may become training labels (conversion log, §6).
4. ~~Add block rotation to the grouped splits so each grouped column carries a mean and a standard deviation~~ — superseded by the 5-fold scaffold CV in notebooks 13–14 (each of the 14 blocks validates exactly once, with 5 forest seeds per fold).
5. Evaluate whether apparent score gains are scientifically defensible.

Step 02:
6. Write the ex-ante quality dimensions, the allowed and prohibited transformations, and the checkable harm criteria. The `Scope and Non-Claims` section below is a starting point, not the standard.

Step 03:
7. Select a public experimental or literature-derived dataset with source or condition differences, a suitable size, and a clear downstream task. Open Polymer remains the method control.

Completed in Step 01: SMILES validation and canonicalization (notebooks 03 and 06), missingness and cross-source conflicts (notebooks 03 and 06), the first controlled contrast where only the data version changes (notebook 08, single fold), and its 5-fold replication plus coverage analysis (notebooks 13–14).

## Scope and Non-Claims

This repository demonstrates data understanding, auditing, and an initial internally validated baseline. It does not claim predictive success on unseen chemical data. In particular:

- No competition leaderboard result is reported.
- Internal validation metrics are not external-test performance.
- The baseline R2 values are random-split results. Notebook 07 finds a 0.040 to 0.422 R2 drop against scaffold and a 0.52 to 0.69 worst-case drop, so those values should not be read as estimates of generalization.
- The three-row public test table is used only to verify the prediction workflow, not to estimate generalization.
- The repository is a work in progress, not a complete thesis contribution.
- The project does not yet establish which preprocessing choices improve real chemical predictions.
- Notebooks 07–12 report single-fold results and are kept unchanged so that previously reported numbers remain reproducible. Primary conclusions now come from the 5-fold scaffold CV in notebooks 13–14; single-fold numbers belong in the appendix. Second-scaffold replication of notebook 10 failed 3 of 4 pre-registered checks, so its fold-1 findings are not carried into the report.

## AI Use

Generative AI was used as an assistant for drafting, code review, documentation, and reproducibility checks. The author remains responsible for verifying data provenance, calculations, interpretations, and all submitted work. Full disclosure is provided in [`AI_USE_DECLARATION.md`](AI_USE_DECLARATION.md).

## Author

**Cai Xiaocheng**  
GitHub: [CaiXiaocheng-Stephy](https://github.com/CaiXiaocheng-Stephy)

