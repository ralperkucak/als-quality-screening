"""How recovered and missed poor tiles differ in their per-class statistics.

Among the tiles in the worst fifth of each region, those the class-averaged
score places in the reviewed fifth (recovered) are compared with those it does
not (missed). For every predicted class whose intersection over union in the
tile is below 0.2 (a failed class), the mean calibrated confidence and the
predicted point share are recorded, so that the two groups can be compared on
how confidently the model predicted the classes it got wrong.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from geoquery_als.rs import criteria as cr  # noqa: E402
from geoquery_als.rs import metrics as mt  # noqa: E402
from geoquery_als.rs import scores as sc  # noqa: E402
from geoquery_als.rs.store import FOLDS, load_units  # noqa: E402

OUT = ROOT / "outputs" / "rs"
BUDGET = 0.20
FAILED = 0.2


def main() -> int:
    rows = []
    for fold in FOLDS:
        units = load_units(fold)
        quality = cr.mean_iou(units.confusion, "union")
        conf = sc.per_class_statistics(units, fold)["calibrated"]
        score = sc.aggregate(conf, units.n_pred, 0.0)
        iou = cr.class_iou(units.confusion)
        k = mt.budget_size(units.n_units, BUDGET)
        worst = np.argsort(quality, kind="stable")[:k]
        picked = set(np.argsort(score, kind="stable")[:k].tolist())
        ref = units.confusion.sum(axis=2)
        for i in worst:
            n = units.n_pred[i]
            pred = n > 0
            share = n / n.sum()
            q = np.nan_to_num(iou[i])
            failed = pred & (q < FAILED)
            good = pred & (q >= 0.5)
            rows.append({
                "fold": fold,
                "outcome": "recovered" if i in picked else "missed",
                "tile_miou": quality[i],
                "failed_classes": int(failed.sum()),
                "failed_conf": conf[i, failed].mean() if failed.any() else np.nan,
                "failed_share": share[failed].sum(),
                "good_conf": conf[i, good].mean() if good.any() else np.nan,
                "unpredicted_reference": int(((ref[i] > 0) & ~pred).sum()),
                "miou_abundant": q[share >= 0.05].mean() if (share >= 0.05).any() else np.nan,
            })
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "outcome_profiles_by_tile.csv", index=False)
    summary = d.groupby("outcome").agg(
        tiles=("fold", "size"),
        tile_miou=("tile_miou", "mean"),
        failed_classes=("failed_classes", "mean"),
        failed_conf=("failed_conf", "mean"),
        failed_conf_median=("failed_conf", "median"),
        failed_share=("failed_share", "median"),
        good_conf=("good_conf", "mean"),
        unpredicted_reference=("unpredicted_reference", "mean"),
        miou_abundant=("miou_abundant", "mean"))
    summary.to_csv(OUT / "outcome_profiles.csv")
    print(summary.round(3).to_string())
    by_region = d.groupby(["fold", "outcome"])[["failed_conf", "miou_abundant"]].mean().unstack()
    print(by_region.round(3).to_string())
    share = d.groupby("outcome")["unpredicted_reference"].apply(lambda s: (s > 0).mean())
    print("share of tiles with a reference class absent from the prediction")
    print(share.round(3).to_string())
    diff, low, high = bootstrap_difference(d)
    print(f"failed-class confidence, missed minus recovered: {diff:.3f} "
          f"[{low:.3f}, {high:.3f}]")
    return 0


def bootstrap_difference(d: pd.DataFrame, draws: int = 4000, seed: int = 0):
    """Hierarchical bootstrap: regions with replacement, then tiles within each."""
    rng = np.random.default_rng(seed)
    folds = d["fold"].unique()
    observed = d.groupby("outcome")["failed_conf"].mean()
    diffs = []
    for _ in range(draws):
        parts = []
        for f in rng.choice(folds, len(folds)):
            g = d[d["fold"] == f]
            parts.append(g.iloc[rng.integers(0, len(g), len(g))])
        m = pd.concat(parts).groupby("outcome")["failed_conf"].mean()
        if len(m) == 2:
            diffs.append(m["missed"] - m["recovered"])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return observed["missed"] - observed["recovered"], low, high


if __name__ == "__main__":
    raise SystemExit(main())
