"""Shared data, split, feature, guard and evaluation utilities for Step 01 experiments.

Notebooks 13, 14 and the later deep-learning baseline import this module so that the
5-fold scaffold partition, features, leakage guards and model evaluation are defined
in exactly one place. Paths are relative to the repository root.
"""

from __future__ import annotations

import json
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.warning")
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
STEP_DIR = ROOT / "step01"
DATA_DIR = STEP_DIR / "neurips-open-polymer-prediction-2025"
SUP_DIR = DATA_DIR / "train_supplement"
ARTIFACT_DIR = STEP_DIR / "baseline_artifacts"
SPLIT_DIR = STEP_DIR / "split_artifacts"
MULTIFOLD_DIR = STEP_DIR / "multifold_artifacts"
FIG_DIR = ROOT / "figures"

TARGETS = ["Tg", "FFV", "Tc", "Density", "Rg"]
SEEDS_MODEL = [42, 7, 2024, 13, 99]
RF_PARAMS = dict(n_estimators=100, n_jobs=-1, random_state=42)
N_GROUPS = 14
N_FOLDS = 5
CLUSTER_CUTOFF = 0.4
D3_THRESHOLD = 0.6

SUPPLEMENT = {
    "d1": {"file": "dataset1.csv", "col": "TC_mean", "target": "Tc"},
    "d3": {"file": "dataset3.csv", "col": "Tg", "target": "Tg"},
    "d4": {"file": "dataset4.csv", "col": "FFV", "target": "FFV"},
}

VERSIONS = [
    {"name": "train", "target": "Tc", "supp": [], "filter": None},
    {"name": "+d1", "target": "Tc", "supp": ["d1"], "filter": None},
    {"name": "train", "target": "Tg", "supp": [], "filter": None},
    {"name": "+d3_all", "target": "Tg", "supp": ["d3"], "filter": None},
    {"name": "+d3_filtered", "target": "Tg", "supp": ["d3"], "filter": "d3_proximity"},
    {"name": "train", "target": "FFV", "supp": [], "filter": None},
    {"name": "+d4", "target": "FFV", "supp": ["d4"], "filter": None},
    {"name": "+d1+d4", "target": "FFV", "supp": ["d4"], "filter": None},
    {"name": "train", "target": "Density", "supp": [], "filter": None},
    {"name": "train", "target": "Rg", "supp": [], "filter": None},
]


# --------------------------------------------------------------------------- #
# Features and structure keys (same definitions as 07 / 08)
# --------------------------------------------------------------------------- #

def smiles_to_fp(smiles: str, radius: int, n_bits: int):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)


def canonical_smiles(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def scaffold_of(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return None


def fingerprint_matrix(fps: Iterable, radius: int, n_bits: int) -> np.ndarray:
    """Bit-vector list -> int8 design matrix; parse failures fall back to methane."""
    fallback = AllChem.GetMorganFingerprintAsBitVect(
        Chem.MolFromSmiles("C"), radius=radius, nBits=n_bits
    )
    return np.vstack(
        [np.array(f if f is not None else fallback, dtype=np.int8) for f in fps]
    )


def max_tanimoto_to_set(src_fps: Iterable, ref_fps: Iterable) -> np.ndarray:
    """For each source row, max Tanimoto similarity to any reference fingerprint."""
    ref = list(ref_fps)
    if not ref:
        return np.zeros(len(list(src_fps)), dtype=float)
    return np.asarray(
        [max(DataStructs.BulkTanimotoSimilarity(fp, ref)) for fp in src_fps],
        dtype=float,
    )


@dataclass
class PolymerData:
    train: pd.DataFrame
    fps: list
    X: np.ndarray
    canon: np.ndarray
    scaffold: np.ndarray
    heavy: np.ndarray
    is_degenerate: np.ndarray
    label_mask: dict
    supp: dict
    radius: int
    n_bits: int
    baseline_config: dict = field(default_factory=dict)
    _dist: np.ndarray | None = None

    @property
    def n(self) -> int:
        return len(self.train)


def load_dataset(with_distance: bool = False, dist_cache: Path | None = None) -> PolymerData:
    with open(ARTIFACT_DIR / "baseline_config.json", encoding="utf-8") as f:
        config = json.load(f)
    radius = config["fingerprint"]["radius"]
    n_bits = config["fingerprint"]["n_bits"]

    train = pd.read_csv(DATA_DIR / "train.csv")
    fps = [smiles_to_fp(s, radius, n_bits) for s in train["SMILES"]]
    X = fingerprint_matrix(fps, radius, n_bits)
    canon = np.array([canonical_smiles(s) for s in train["SMILES"]], dtype=object)
    scaffold = np.array([scaffold_of(s) for s in train["SMILES"]], dtype=object)
    mols = [Chem.MolFromSmiles(s) for s in train["SMILES"]]
    heavy = np.array([m.GetNumHeavyAtoms() if m is not None else 0 for m in mols], dtype=int)
    is_degenerate = (heavy <= 3) | np.isin(scaffold, [None, ""])
    label_mask = {t: train[t].notna().to_numpy() for t in TARGETS}

    supp = {}
    for key, spec in SUPPLEMENT.items():
        df = pd.read_csv(SUP_DIR / spec["file"])
        df = df[["SMILES", spec["col"]]].rename(columns={spec["col"]: "value"})
        df = df.dropna(subset=["SMILES", "value"]).reset_index(drop=True)
        df["canon"] = df["SMILES"].apply(canonical_smiles)
        df["scaffold"] = df["SMILES"].apply(scaffold_of)
        sfp = [smiles_to_fp(s, radius, n_bits) for s in df["SMILES"]]
        df["fp_ok"] = [f is not None for f in sfp]
        fallback = AllChem.GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles("C"), radius=radius, nBits=n_bits
        )
        df["fp"] = [f if f is not None else fallback for f in sfp]
        df["supp_key"] = key
        df["supp_target"] = spec["target"]
        supp[key] = df

    ds = PolymerData(
        train=train, fps=fps, X=X, canon=canon, scaffold=scaffold, heavy=heavy,
        is_degenerate=is_degenerate, label_mask=label_mask, supp=supp,
        radius=radius, n_bits=n_bits, baseline_config=config,
    )
    if with_distance:
        ds._dist = jaccard_distance_matrix(ds.fps, cache_path=dist_cache)
    return ds


def jaccard_distance_matrix(fps: list, cache_path: Path | None = None) -> np.ndarray:
    """Symmetric 1 - Tanimoto matrix (float32), optionally cached to disk."""
    if cache_path is not None and cache_path.exists():
        mat = np.load(cache_path)
        if mat.shape == (len(fps), len(fps)):
            return mat
    n = len(fps)
    mat = np.empty((n, n), dtype=np.float32)
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        mat[i] = 1.0 - np.asarray(sims, dtype=np.float32)
    mat = np.minimum(mat, mat.T)
    np.fill_diagonal(mat, 0.0)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, mat)
    return mat


def get_distance(ds: PolymerData, cache_path: Path | None = None) -> np.ndarray:
    if ds._dist is None:
        ds._dist = jaccard_distance_matrix(ds.fps, cache_path=cache_path)
    return ds._dist


# --------------------------------------------------------------------------- #
# 14 scaffold blocks (same merge rule as 07)
# --------------------------------------------------------------------------- #

def merge_to_n_blocks(ids: np.ndarray, dist: np.ndarray, n_blocks: int) -> dict:
    """Merge the smallest block into its nearest neighbour until n_blocks remain."""
    ids = np.asarray(ids)
    if ids.dtype != object:
        ids = ids.astype(np.int64)
    blocks = {k: np.flatnonzero(ids == k) for k in pd.unique(ids)}
    while len(blocks) > n_blocks:
        small_key = min(blocks, key=lambda k: len(blocks[k]))
        small_pos = blocks.pop(small_key)
        best_key, best_dist = None, np.inf
        for k, member_pos in blocks.items():
            mean_dist = float(dist[np.ix_(small_pos, member_pos)].mean())
            if mean_dist < best_dist:
                best_key, best_dist = k, mean_dist
        blocks[best_key] = np.union1d(blocks[best_key], small_pos)
    return blocks


def build_scaffold_blocks(ds: PolymerData, dist: np.ndarray | None = None,
                          n_blocks: int = N_GROUPS) -> dict:
    """Deterministic 14-block scaffold partition of all 7,973 main-table rows."""
    if dist is None:
        dist = get_distance(ds)
    groups = np.where(
        ds.is_degenerate,
        np.array([f"degenerate_{i}" for i in range(ds.n)], dtype=object),
        ds.scaffold,
    )
    return merge_to_n_blocks(groups, dist, n_blocks)


# --------------------------------------------------------------------------- #
# 5-fold scaffold cross-validation (one saved partition, read by all experiments)
# --------------------------------------------------------------------------- #

def partition_blocks_into_folds(blocks: dict, n_folds: int = N_FOLDS) -> list[list]:
    """Assign every block to exactly one fold, balancing fold sizes (LPT + local swap).

    `n_folds` must divide the block count for "every block validates exactly once";
    with 14 blocks and 5 folds this was not possible, so the 14 blocks are
    distributed 3/3/3/3/2 across 5 folds: each block appears in validation
    exactly once, and the five validation sets cover all 14 blocks.
    """
    keys = sorted(blocks, key=lambda k: (-len(blocks[k]), str(k)))
    groups: list[list] = [[] for _ in range(n_folds)]
    totals = [0] * n_folds
    for k in keys:
        f = int(np.argmin(totals))
        groups[f].append(k)
        totals[f] += len(blocks[k])

    # local-search improvement: swap or move a block if it reduces the size spread
    def spread(ts):
        return max(ts) - min(ts)

    improved = True
    while improved:
        improved = False
        for i in range(n_folds):
            for j in range(n_folds):
                if i == j:
                    continue
                for a in list(groups[i]):
                    for b in list(groups[j]) + [None]:
                        if b is None:
                            if len(groups[i]) <= 1:
                                continue
                            new_i, new_j = totals[i] - len(blocks[a]), totals[j] + len(blocks[a])
                            cand = groups[i].copy(); cand.remove(a)
                            cand_j = groups[j] + [a]
                        else:
                            new_i = totals[i] - len(blocks[a]) + len(blocks[b])
                            new_j = totals[j] - len(blocks[b]) + len(blocks[a])
                            cand = groups[i].copy(); cand.remove(a); cand.append(b)
                            cand_j = groups[j].copy(); cand_j.remove(b); cand_j.append(a)
                        old = spread(totals)
                        new = spread([new_i if k == i else new_j if k == j else totals[k]
                                      for k in range(n_folds)])
                        if new < old:
                            groups[i], groups[j] = cand, cand_j
                            totals[i], totals[j] = new_i, new_j
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
    return groups


def fold_splits_from_groups(blocks: dict, fold_groups: list[list]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (train_pos, val_pos) over all rows for each fold."""
    all_pos = np.arange(sum(len(v) for v in blocks.values()))
    out = []
    for group in fold_groups:
        val_keys = set(group)
        va = np.sort(np.concatenate([blocks[k] for k in group]))
        tr = np.sort(np.concatenate([v for k, v in blocks.items() if k not in val_keys]))
        assert len(tr) + len(va) == len(all_pos)
        assert len(set(tr).intersection(va)) == 0
        out.append((tr.astype(np.int64), va.astype(np.int64)))
    return out


def leakage_stats(dist: np.ndarray, val_pos: np.ndarray, train_pos: np.ndarray,
                  sample: int = 1500, seed: int = 0) -> dict:
    """Mean / p50 / p95 of each validation row's max Tanimoto to training rows."""
    va = np.asarray(val_pos)
    if len(va) > sample:
        va = np.random.default_rng(seed).choice(va, sample, replace=False)
    maxima = 1.0 - dist[np.ix_(va, train_pos)].min(axis=1)
    return {
        "mean_max_tanimoto": float(maxima.mean()),
        "p50_max_tanimoto": float(np.percentile(maxima, 50)),
        "p95_max_tanimoto": float(np.percentile(maxima, 95)),
    }


def make_fold_artifact(ds: PolymerData, dist: np.ndarray | None = None,
                       n_blocks: int = N_GROUPS, n_folds: int = N_FOLDS,
                       output_path: Path = MULTIFOLD_DIR / "scaffold_5fold_indices.npz") -> dict:
    """Build and save the single authoritative 5-fold partition."""
    if dist is None:
        dist = get_distance(ds)
    blocks = build_scaffold_blocks(ds, dist, n_blocks=n_blocks)
    assert len(blocks) == n_blocks
    groups = partition_blocks_into_folds(blocks, n_folds=n_folds)
    folds = fold_splits_from_groups(blocks, groups)

    payload = {
        "scheme": np.array("group5_14blocks_5folds", dtype=str),
        "n_blocks": np.array(n_blocks, dtype=int),
        "n_folds": np.array(n_folds, dtype=int),
        "block_sizes": np.array([len(blocks[k]) for k in blocks], dtype=int),
    }
    for f, (tr, va) in enumerate(folds, start=1):
        payload[f"fold{f}_train"] = tr
        payload[f"fold{f}_val"] = va
        payload[f"fold{f}_blocks"] = np.array(sorted(groups[f - 1]), dtype=object)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return {"blocks": blocks, "groups": groups, "folds": folds, "path": output_path}


def load_fold_artifact(path: Path = MULTIFOLD_DIR / "scaffold_5fold_indices.npz") -> dict:
    """Read the saved 5-fold partition; never regenerate splits inside experiments."""
    if not path.exists():
        raise FileNotFoundError(f"Missing 5-fold partition {path}; run the split builder first.")
    z = np.load(path, allow_pickle=True)
    n_folds = int(z["n_folds"])
    folds = [(z[f"fold{f}_train"].astype(int), z[f"fold{f}_val"].astype(int))
             for f in range(1, n_folds + 1)]
    groups = [list(z[f"fold{f}_blocks"]) for f in range(1, n_folds + 1)]
    return {"folds": folds, "groups": groups, "path": path, "raw": z}


# --------------------------------------------------------------------------- #
# Leakage guard, addition sets and model evaluation
# --------------------------------------------------------------------------- #

def build_addition_set(ds: PolymerData, tr_pos: np.ndarray, va_pos: np.ndarray,
                       target: str, supp_keys: list[str],
                       extra_filter: Callable | None = None,
                       d3_threshold: float = D3_THRESHOLD) -> pd.DataFrame | None:
    """Supplementary rows admitted for `target` under canonical + scaffold guards."""
    m = ds.label_mask[target]
    val_canon = set(ds.canon[va_pos][m[va_pos]]) - {None, ""}
    val_scaffold = set(ds.scaffold[va_pos][m[va_pos]]) - {None, ""}

    frames = []
    for key in supp_keys:
        df = ds.supp[key]
        if (df["supp_target"] != target).all():
            continue
        if key == "d3" and target == "Tg":
            df = df.copy()
            ref_pos = tr_pos[m[tr_pos]]
            df["max_sim_to_train"] = max_tanimoto_to_set(
                df["fp"].tolist(), [ds.fps[i] for i in ref_pos]
            )
        frames.append(df)
    if not frames:
        return None

    cand = pd.concat(frames, ignore_index=True)
    blocked_canon = cand["canon"].isin(val_canon)
    blocked_scaffold = cand["scaffold"].isin(val_scaffold)
    keep = ~(blocked_canon | blocked_scaffold)
    if extra_filter == "d3_proximity":
        keep &= cand["max_sim_to_train"] >= d3_threshold
    elif extra_filter is not None:
        keep &= extra_filter(cand)

    out = cand.loc[keep].copy()
    out.attrs.update({
        "n_candidates": len(cand),
        "blocked_canon": int(blocked_canon.sum()),
        "blocked_scaffold": int((blocked_scaffold & ~blocked_canon).sum()),
    })
    return out


def run_rf(X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
           seeds: list[int] = SEEDS_MODEL, params: dict = RF_PARAMS) -> dict:
    """Mean/std of MAE, RMSE, R2 over forest seeds on a fixed row split."""
    rows = []
    for seed in seeds:
        model = RandomForestRegressor(**{**params, "random_state": seed})
        model.fit(X_tr, y_tr)
        pred = model.predict(X_va)
        rows.append({
            "MAE": mean_absolute_error(y_va, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_va, pred))),
            "R2": r2_score(y_va, pred),
        })
    mm = pd.DataFrame(rows)
    return {
        "MAE_mean": mm["MAE"].mean(), "MAE_std": mm["MAE"].std(ddof=0),
        "RMSE_mean": mm["RMSE"].mean(), "RMSE_std": mm["RMSE"].std(ddof=0),
        "R2_mean": mm["R2"].mean(), "R2_std": mm["R2"].std(ddof=0),
    }


def run_version(ds: PolymerData, tr_pos: np.ndarray, va_pos: np.ndarray,
                version: dict, seeds: list[int] = SEEDS_MODEL,
                d3_threshold: float = D3_THRESHOLD) -> tuple[dict, pd.DataFrame | None]:
    """Run one (fold, version) cell and return metrics plus the admitted source rows."""
    target = version["target"]
    m = ds.label_mask[target]
    tr_lab = tr_pos[m[tr_pos]]
    va_lab = va_pos[m[va_pos]]
    X_tr = ds.X[tr_lab]
    y_tr = ds.train[target].to_numpy(dtype=float)[tr_lab]
    X_va = ds.X[va_lab]
    y_va = ds.train[target].to_numpy(dtype=float)[va_lab]

    added = None
    if version["supp"]:
        added = build_addition_set(
            ds, tr_pos, va_pos, target, version["supp"],
            extra_filter=version["filter"], d3_threshold=d3_threshold,
        )
        if added is not None and len(added):
            X_add = np.vstack([np.array(f, dtype=np.int8) for f in added["fp"]])
            X_tr = np.vstack([X_tr, X_add])
            y_tr = np.r_[y_tr, added["value"].to_numpy(dtype=float)]

    metrics = run_rf(X_tr, y_tr, X_va, y_va, seeds=seeds)
    metrics.update({
        "version": version["name"], "target": target,
        "n_train_base": len(tr_lab), "n_train_added": len(y_tr) - len(tr_lab),
        "n_train": len(y_tr), "n_val": len(va_lab),
    })
    return metrics, added


def probe_ratio(model: RandomForestRegressor, X_src: np.ndarray, y_src: np.ndarray,
                ref_val_mae: float) -> dict:
    """Frozen-model probe on a source, normalised by the fold's train-internal val MAE."""
    pred = model.predict(X_src)
    mae = mean_absolute_error(y_src, pred)
    rmse = float(np.sqrt(mean_squared_error(y_src, pred)))
    return {
        "probe_MAE": mae, "probe_RMSE": rmse,
        "ref_val_MAE": ref_val_mae, "MAE_ratio_vs_ref": mae / ref_val_mae,
    }


def delta_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (target, version) summary across folds: mean/std/positive folds + sigma multiples."""
    base_by_target = (
        rows[rows["version"] == "train"]
        .groupby("target")[["R2_std", "RMSE_std"]]
        .mean()
    )
    out = []
    for (target, version), g in rows.groupby(["target", "version"], sort=False):
        sigma_r2 = float(base_by_target.loc[target, "R2_std"]) if target in base_by_target.index else np.nan
        sigma_rmse = float(base_by_target.loc[target, "RMSE_std"]) if target in base_by_target.index else np.nan
        if version == "train":
            out.append({
                "target": target, "version": version, "n_folds": len(g),
                "delta_R2_mean": np.nan, "delta_R2_std": np.nan,
                "pos_delta_R2_folds": np.nan, "delta_RMSE_mean": np.nan,
                "delta_RMSE_std": np.nan, "pos_delta_RMSE_folds": np.nan,
                "sigma_R2": sigma_r2, "sigma_RMSE": sigma_rmse,
                "sigma_mult_R2": np.nan, "sigma_mult_RMSE": np.nan,
            })
            continue
        d_r2 = g["delta_R2"].to_numpy(dtype=float)
        d_rmse = g["delta_RMSE"].to_numpy(dtype=float)
        out.append({
            "target": target, "version": version, "n_folds": len(g),
            "delta_R2_mean": float(np.nanmean(d_r2)),
            "delta_R2_std": float(np.nanstd(d_r2, ddof=0)),
            "pos_delta_R2_folds": int(np.nansum(d_r2 > 0)),
            "delta_RMSE_mean": float(np.nanmean(d_rmse)),
            "delta_RMSE_std": float(np.nanstd(d_rmse, ddof=0)),
            "pos_delta_RMSE_folds": int(np.nansum(d_rmse < 0)),
            "sigma_R2": sigma_r2, "sigma_RMSE": sigma_rmse,
            "sigma_mult_R2": float(np.nanmean(d_r2) / sigma_r2) if sigma_r2 > 0 else np.nan,
            "sigma_mult_RMSE": float(-np.nanmean(d_rmse) / sigma_rmse) if sigma_rmse > 0 else np.nan,
        })
    return pd.DataFrame(out)
