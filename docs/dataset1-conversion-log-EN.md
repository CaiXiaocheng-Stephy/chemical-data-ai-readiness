# Dataset1 Thermal Conductivity Conversion Log

**16 December 2026 · Audit version · Integration into the training set on hold**

This log answers two questions. Can the `Tc` column of the main table be reproduced from `TC_mean` of the supplementary table? After removing structures already covered by the main table, can the remaining data be used for augmentation?

- **The overlapping part is used for verification only.** The 874 supplementary records correspond to 866 unique canonical structures, of which 737 are already covered by all main-table structures that carry a Tc value. These 737 structures must not be treated as new samples or as an independent test set.
- **The 3 discrepant pairs relate to the deduplication rule.** Notebook 06 reported 3 discordant pairs when the first record was retained. When the median is taken per identical raw SMILES, all 737 pairs agree within tolerance. Only 5 shared structures have more than one record, and there is no evidence yet that the organisers actually applied the median. The discrepancy is therefore not attributed to measurement noise at this stage.
- **The 129 novel structures are candidates.** Whole-table means are close, but the novel group has a high-value tail. Verify the structure mapping, units, simulation conditions and origin of high values for the novel group before deciding whether to augment.

This document records the audit and the conversion plan only. Raw labels are not overwritten, records are not deleted, no merged training table is generated, and no model is retrained. **Done** means a saved result or direct evidence verifiable in this session exists; **provisional** means it depends on a mapping or assumption still to be verified; **pending** means evidence or an experiment is still missing.

## 1. Data Sources and Units

The data root is `step01/neurips-open-polymer-prediction-2025/`. Row numbers use the **0-based index** after reading the raw CSV, excluding the header. In a spreadsheet with a header row, the row number is the index plus 2.

| Check item | Main table | Supplementary table | Evidence and status |
|---|---|---|---|
| File | `train.csv` | `train_supplement/dataset1.csv` | Done, 03 §2–3 |
| Size and fields | 7,973 rows × 7 columns; id, SMILES and Tc used | 874 rows × 2 columns; SMILES, TC_mean; no id | Done; the supplementary table must retain its original index |
| Property and source | Thermal conductivity from molecular dynamics simulations | The organisers' earlier thermal conductivity simulation results | [Competition data description](https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/data); the two tables must not be treated as independent experimental replicates |
| Unit | W/(m·K) | Compared on the same scale for now; the legacy field has not been verified separately | Confirmed for the main table. Supplementary values are kept as-is with no scaling applied |
| Aggregation and conditions | Upstream generation rule for Tc still to be traced | Averaging target, number of replicates, temperature, pressure and simulation protocol of TC_mean still to be traced | Pending; matching field names and numeric agreement are insufficient to prove equivalent definitions |

**File fingerprints (SHA-256).** The values below correspond to the file versions read in this session. Compare fingerprints before re-running after any file update; if they differ, regenerate the row index and the pairing table.

```text
train.csv     1F79C85C785698E8C3499D99721ADFE3BE9660A487F137A923DD34EB7EF845E1
dataset1.csv  17B229B256FE08DAC2A5AC0B3FDB44686E3601221F54E14E565B234BC6ED5666
```

## 2. Structure Conversion and Count Verification

[03 §4, §8](../step01/03-Data%20Audit%20and%20Supplement%20Assessment.ipynb) and [06 §1, §3](../step01/06-Cross-Source%20Consistency%20Analysis.ipynb) have completed RDKit parsing and canonicalisation. Structures are parsed with `MolFromSmiles` and canonical keys are produced with `MolToSmiles`. Polymer attachment points `*` are retained; no desalting, largest-fragment extraction or repeat-unit rewriting was applied. Successful parsing only means the string is readable.

| Count check | Train | Dataset1 |
|---|---:|---:|
| Parsed successfully | 7,973 / 7,973 | 874 / 874 |
| Rows with non-null thermal conductivity | 737 | 874 |
| Unique raw SMILES (read-only check this session) | 7,973 | 867 |
| Unique canonical SMILES (whole table) | 7,973 | 866 |
| Rows beyond the first per structure after canonicalisation | 0 | 8 |
| Unique canonical structures carrying thermal conductivity | 737 | 866 |
| Share of labelled structures overlapping the other table | 737 / 737 = 100% | 737 / 866 = 85.10% |

The [overlap result](../step01/cross_source_artifacts/overlap_audit.csv) shows 737 for both the raw-string intersection and the canonical-structure intersection. Dataset1 contributes **866 − 737 = 129** canonical structures not present anywhere in Train, i.e. 14.90%. The figure 8 is the number of surplus rows and must not be read as 8 duplicate structure groups.

Checking by raw string in this session found 5 duplicate groups with 12 rows in total, i.e. 7 surplus rows. All 5 groups fall inside the overlapping part. The remaining 130 unmatched raw strings correspond to the 129 novel canonical structures. Indices 872 and 873 have identical atom connectivity and differ only in the alternating single/double bond notation of one six-membered ring, with labels 0.176 and 0.155. **Provisional**: these two entries are assumed to map to the same canonical structure and must be verified against the row-by-row RDKit mapping exported per §6. The novel-group statistics below retain this assumption and the raw-string basis so they can be re-checked.

## 3. Label Discrepancies for Shared Structures

### 3.1 Baseline Result from Notebook 06 · Done

Both tables first drop rows with a missing target, then retain the first record per `canon`, then inner-join on that key. The criterion follows `np.isclose(Tc, TC_mean)`, i.e. an absolute difference not exceeding `1e-8 + 1e-5 × |TC_mean|`. This tolerance is for numerical comparison and does not substitute for a physical error criterion.

| [Pairwise statistics](../step01/cross_source_artifacts/tc_pairwise_diff_stats.csv) | Result |
|---|---:|
| Agreement within tolerance | 734 / 737 (99.59%) |
| Outside tolerance | 3 / 737 (0.41%) |
| Mean absolute difference / median absolute difference | 0.00021264 / 0 |
| Relative difference > 5% / > 10% | 2 pairs (0.27%) / 1 pair (0.14%) |
| Kendall τ | 0.999284 |

Relative difference is `100 × |a − b| / max(|(a + b)/2|, 1e-9)`, where a is Tc and b is the supplementary value. The 5% and 10% thresholds come from the project description. The pair exceeding 10% is also included in the set exceeding 5%.

### 3.2 Details of the Three Discrepant Pairs · Read-only verification done this session

All records sharing each raw SMILES were looked up. The table preserves input order; absolute and relative differences are computed from the first record. Values are rounded here; computations used full precision.

| ID | Train index / id | Raw SMILES | Tc | Dataset1 index → TC_mean | Abs. diff. | Rel. diff. | Group median |
|---|---|---|---:|---|---:|---:|---:|
| A01 | 3407 / 933916766 | `*/C=C/*` | 0.394000 | 4 → 0.526, 5 → 0.262 | 0.132000 | 28.70% | 0.394000 |
| A02 | 6243 / 1693536620 | `*/C=C/CCC*` | 0.266550 | 14 → 0.2535, 15 → 0.2796 | 0.013050 | 5.02% | 0.266550 |
| A03 | 7799 / 2102601525 | `*/C=C/CCCCCCCC*` | 0.368833 | 19 → 0.357167, 20 → 0.380500 | 0.011667 | 3.21% | 0.368833 |

Each of these three groups contains two records, so mean and median coincide. Three groups alone cannot distinguish the two rules. The two values in A01 differ by 0.264, and the conditions and provenance of both records still need to be traced. A02 and A03 likewise keep all original values; no rows are deleted and the main table is not modified.

### 3.3 Distinguishing the Aggregation Rule with Two Further Groups · Added this session

| Train id | Dataset1 raw index and value | Train Tc | Group mean | Group median |
|---|---|---:|---:|---:|
| 1639915624 | 11–13 → 0.248667, 0.272, 0.244 | 0.248667 | 0.254889 | 0.248667 |
| 1197104268 | 445–447 → 0.256, 0.258, 0.235 | 0.256000 | 0.249667 | 0.256000 |

This test uses the 737 identical raw strings as keys and changes the aggregation rule on the same sample. The other 732 shared structures each have only one supplementary record.

| Rule | Within tolerance | Discordant | Mean absolute difference |
|---|---:|---:|---:|
| First record (reproduces 06) | 734 | 3 | 0.00021264 |
| Arithmetic mean within group | 735 | 2 | 0.00001704 |
| Median within group | 737 | 0 | < 1 × 10⁻¹⁵ |

**Decision**: the log retains the original 06 basis and treats the median as a provenance hypothesis. Fitting the main table cannot be used to back-infer the reliability of each individual legacy simulation record, nor to justify automatically merging data generated under different conditions. Determining the original generation rule still requires an explanation from the organisers or their processing script.

## 4. Distribution Shift and High-Value Review

### 4.1 Descriptive Statistics

The first two rows come from 03 §8.6 and retain that table's row weighting. The last two rows are added this session. Standard deviations are sample standard deviations; quartiles use linear interpolation.

| Sample definition | n | Mean | Median | SD | Min | Q1 | Q3 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train with Tc | 737 | 0.256334 | 0.236 | 0.089538 | 0.0465 | 0.186000 | 0.330500 | 0.524 |
| Dataset1 raw, whole table | 874 | 0.256817 | 0.237 | 0.101249 | 0.0465 | 0.186575 | 0.324875 | 1.590 |
| Unmatched by raw string | 130 | 0.257701 | 0.233 | 0.152011 | 0.0910 | 0.195000 | 0.293250 | 1.590 |
| Novel structures, median applied to 872/873 for now | 129 | 0.258416 | 0.235 | 0.152379 | 0.0910 | 0.198000 | 0.294000 | 1.590 |

### 4.2 Two-Sample KS Comparison · Added this session

Differences are marked as supplementary group minus Train. D is the maximum absolute distance between the two empirical cumulative distribution functions. The whole table and the novel group answer different questions.

| Sample compared with Train | Mean diff. | Median diff. | KS D | Two-sided p | Interpretation |
|---|---:|---:|---:|---:|---|
| All 874 rows | +0.000483 | +0.001 | 0.02148 | No inference | 737 structures are shared, so the independent-sample assumption does not hold |
| 130 unmatched rows | +0.001367 | −0.003 | 0.13380 | 0.03234 | Comparison before deduplication; duplicate weighting is possible |
| 129 novel structures (provisional) | +0.002081 | −0.001 | 0.13242 | 0.03642 | Maximum cumulative proportion gap of about 13.24 percentage points against the main table, located near 0.314 |

**Computation and limits**: values come from the read-only CSV check in this session and were not written back into the notebook. p is the exact permutation tail probability under the exchangeability assumption, conditional on the pooled sample values and group sizes, with ties handled in blocks. To recompute, sort the pooled sample, count the possible allocations of the two groups position by position, evaluate whether D reaches the observed value only at the end of each block of identical values, and take the proportion that reaches or exceeds it. The p values from the conventional continuous-distribution KS algorithm may differ slightly. Structural similarity, source dependence and multiple exploratory comparisons limit inference; these results cannot be used to declare labels erroneous or to reject merging outright.

### 4.3 High-Value Tail · Located, cause still to be traced

Section 8.9 of 03 lists 5 rows above the Train maximum of 0.524. Index 4 with 0.526 belongs to A01. The other 4 rows match no raw string in Train.

| Dataset1 index | 803 | 851 | 853 | 856 |
|---|---:|---:|---:|---:|
| TC_mean | 0.571 | 1.590 | 0.582 | 0.685 |

With 1.590 included, the provisional novel group has a mean of 0.258416; removing that single point as a sensitivity check lowers the mean to 0.248013, below the Train value of 0.256334. **A single point is enough to reverse the sign of the mean difference.** The original record is retained, and index 851 should be checked first for unit, simulation conditions, original replicates and structural identity. Values must not be deleted merely for falling outside the main-table range.

## 5. Literature Requirements and Completion Status

Based on Parrondo-Pizarro et al., [Journal of Cheminformatics 17, 163 (2025)](https://doi.org/10.1186/s13321-025-01103-3), Figure 1 on pp. 3–5, Figures 2–3 on pp. 7–8, and Tables 1–3 on pp. 9–10. The table below maps the paper's methods onto project check items; these are not acceptance thresholds set by the authors.

| Check item | Literature requirement vs. what I did | Evidence or next step |
|---|---|---|
| Source size, overlap and novel contribution | Done | §2, both denominators retained |
| Structure standardisation, duplicate aggregation | Partially done | §3 compares three rules. A canonical-key mapping table still needs to be exported to verify 872 and 873 |
| Numerical discrepancies for shared structures | Done | §3, three detailed pairs plus two further counter-examples |
| Property distribution, quantiles and KS | Partially done | §4; novel-group results await canonical-key re-verification; 03 already has whole-table histograms |
| Distribution shape, outliers and range | Partially done | 5 high-value rows located; skewness, kurtosis and provenance of high values still to be added |
| Within- and between-source chemical space | Pending | The Dataset2 analysis in 03 cannot substitute for Dataset1. Compute nearest-neighbour similarity between novel structures and the main table per §6 |
| Property comparability and data provenance (project addition) | Partially done | Main-table units and legacy simulation source checked; legacy field definitions and conditions still to be checked |
| Fixed test fold for comparing integration strategies | Pending | 06 only performs frozen-model inference. Compare error before and after augmentation per §6 |

The paper's case studies suggest that "changed sample composition" and "systematic label shift for the same structure" should be examined separately. The more direct findings here are that the overlapping part is sensitive to the aggregation rule and that the novel part shows a tail difference. The two require separate verification.

## 6. To-Do and Acceptance Criteria

Add evidence in the following order. The first two items determine whether candidate data may be converted into training labels.

1. **Verify legacy simulation metadata.** Trace the unit, averaging target, number of replicates, simulation temperature and pressure of `TC_mean`, and the main-table filtering rule, from the competition Data page, organiser notes or the original data dictionary. Record the source, version, field and exact location. Where units agree, record a factor of 1; only where a genuine unit difference exists, record the formula and an example. Mark fields that cannot be found as unknown, keep the original values, and hold the merge.
2. **Re-verify the canonical-key mapping.** Preserve the original index after `add_canonical` in 06 and before any `drop_duplicates`. Per `canon`, output the list of original indices, the number of raw strings, all values, the first value, the mean and the median. Exclude null keys, aggregate, then validate with a one-to-one join. Acceptance: 866 keys, 737 shared, 129 novel, and an explicit statement of whether 872 and 873 share a key. If not, update §3–4 according to the actual mapping.
3. **Re-check the distribution and high values.** Exclude the overlap using all Train canonical keys, then compare against the 737 labelled structures. Recompute mean, median, D and p under the §4 rules, and add skewness, excess kurtosis and the two ECDFs. For each of the 4 novel high values, add provenance, reviewer and the reason for retaining or quarantining it. Report results both with and without index 851 at minimum.
4. **Check the coverage of novel structures.** Reuse the Morgan radius-2, 2,048-bit fingerprints from 06. For each novel structure compute the maximum Tanimoto similarity to the 737 labelled main-table structures. Also compute within-group nearest neighbours for both groups excluding self, and report medians, quartiles and distribution plots. Mark the high-value points above and judge whether they sit in sparse regions of the training set.
5. **Verify whether merging is worthwhile.** Only after the comparability checks above. First group the main table and candidate structures uniformly, fix the main-table validation fold, and exclude supplementary samples belonging to the same group as the validation fold. Using identical fingerprints, model, hyperparameters and random seeds, compare "Train only" against "Train plus approved novel structures". Report per fold the number added, MAE, RMSE, R² and paired differences, with mean and variability. Do not claim augmentation helps before this verification.

**Limits of the existing model results**: the [06 frozen-model probe](../step01/cross_source_artifacts/probe_consistency_table.csv) gives an MAE of 0.027499 on the 874 rows against an internal validation MAE of 0.033162, a ratio of 0.829. Because structures overlap heavily and no retraining was performed, this result cannot estimate the generalisation error on novel structures and does not demonstrate any benefit from merging.

### Verification Example (not yet run)

The block below can go in a separate cell of 06 after `train_c` and `d1_c` are created. It builds the audit table in memory only and preserves the original index. If an assertion fails, inspect the corresponding group first and suspend citation of provisional results.

```python
import numpy as np
from scipy.stats import ks_2samp

t = train_c.dropna(subset=["canon", "Tc"])[["id", "canon", "Tc"]].copy()
d = d1_c.dropna(subset=["canon", "TC_mean"]).copy()
d["source_idx"] = d.index
g = d.groupby("canon", sort=False).agg(
    rows=("source_idx", list), strings=("SMILES", "nunique"),
    values=("TC_mean", list), first_value=("TC_mean", "first"),
    mean_value=("TC_mean", "mean"), median_value=("TC_mean", "median")
).reset_index()
shared = t.merge(g, on="canon", validate="one_to_one")
novel = g.loc[~g["canon"].isin(train_c["canon"].dropna())]
display(g[g["rows"].str.len() > 1])
assert (len(g), len(shared), len(novel)) == (866, 737, 129)
assert [872, 873] in novel["rows"].tolist()
for rule in ["first_value", "mean_value", "median_value"]:
    mask = ~np.isclose(shared["Tc"], shared[rule], rtol=1e-5, atol=1e-8)
    print(rule, int(mask.sum()), (shared["Tc"] - shared[rule]).abs().mean())
    display(shared.loc[mask, ["id", "canon", "rows", "values", "Tc", rule]])

x, y = t["Tc"], novel["median_value"]
print(y.describe(), y.skew(), y.kurt())
print("KS D =", ks_2samp(x, y).statistic)
```

To recompute the tie-aware permutation p of §4, run the following block afterwards. It computes the two-sided tail probability from integer path counts and suits the sample sizes in this log. Do not perform independent-sample inference on the full set of shared structures.

```python
from math import comb

def ks_permutation_p(x, y):
    a, b = len(x), len(y)
    pooled = np.sort(np.concatenate([x, y]))
    cutoff = round(ks_2samp(x, y).statistic * a * b)
    paths = [1] + [0] * b
    for n in range(1, a + b + 1):
        block_end = n == a + b or pooled[n - 1] != pooled[n]
        for j in range(min(n, b), -1, -1):
            if j:
                paths[j] += paths[j - 1]
            if block_end and abs(n * b - j * (a + b)) >= cutoff:
                paths[j] = 0
    total = comb(a + b, b)
    return (total - paths[b]) / total

print("Two-sided p =", ks_permutation_p(x, y))
```
