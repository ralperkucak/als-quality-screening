"""Tiles that the screening recovers and tiles that it misses, one per region.

Each column shows one 2 km tile: the reference labels and the prediction of
the patch with the most points in which they disagree, and below them the per-class statistics of
the whole tile that enter the score and the criterion, namely the mean
calibrated confidence of each predicted class and the intersection over union
of each class. The tiles are taken from the scenes cached for display, the
first one by tile identifier with the required outcome in each region.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "rs"))

from geoquery_als.rs import criteria as cr  # noqa: E402
from geoquery_als.rs import scores as sc  # noqa: E402
from geoquery_als.rs.store import CLASS_NAMES, FOLDS, load_units  # noqa: E402
from geoquery_als.rs.style import (CLASS_COLOUR, CLASS_LABEL, COL_WIDE,  # noqa: E402
                                   DOMAIN_COLOUR, INK, apply_style, save)

gallery = importlib.import_module("13_figure_gallery")
FIG = Path(os.environ.get("RS_FIGDIR", ROOT / "manuscript_rs" / "figures"))
CELL = 0.5


def worst_patch(cloud):
    """The patch of the tile holding the most points where prediction and
    reference disagree."""
    patch = cloud["patch_of"].astype(np.int64)
    wrong = cloud["reference"] != cloud["prediction"]
    return np.bincount(patch[wrong], minlength=patch.max() + 1).argmax()


def label_image(cloud, field, patch):
    """Top-of-canopy label raster of one patch, gaps filled."""
    keep = cloud["patch_of"] == patch
    x, y, z = cloud["xy"][keep, 0], cloud["xy"][keep, 1], cloud["z"][keep]
    lab = cloud[field][keep].astype(np.int64)
    xi = np.floor((x - x.min()) / CELL).astype(np.int64)
    yi = np.floor((y - y.min()) / CELL).astype(np.int64)
    w, h = xi.max() + 1, yi.max() + 1
    order = np.argsort(z)
    flat = (yi * w + xi)[order]
    grid = np.full(w * h, -1, dtype=np.int64)
    grid[flat] = lab[order]
    height = np.full(w * h, np.nan)
    height[flat] = z[order]
    grid, height = grid.reshape(h, w), height.reshape(h, w)
    empty = grid < 0
    if empty.any():
        idx = ndimage.distance_transform_edt(empty, return_distances=False,
                                             return_indices=True)
        grid = grid[tuple(idx)]
        height = height[tuple(idx)]
    shade = gallery.hillshade(height)
    rgb = np.zeros((h, w, 3))
    for c, name in enumerate(CLASS_NAMES):
        rgb[grid == c] = plt.matplotlib.colors.to_rgb(CLASS_COLOUR[name])
    return np.clip(rgb * (0.35 + 0.65 * shade[..., None]), 0, 1), grid


def tile_statistics(region):
    units = load_units(region)
    quality = cr.mean_iou(units.confusion, "union")
    conf = sc.per_class_statistics(units, region)["calibrated"]
    score = sc.aggregate(conf, units.n_pred, 0.0)
    rank = np.empty(units.n_units, dtype=int)
    rank[np.argsort(score, kind="stable")] = np.arange(1, units.n_units + 1)
    iou = cr.class_iou(units.confusion)
    index = {uid: i for i, uid in enumerate(units.unit_id)}
    return units, quality, conf, iou, rank, index


def class_panel(ax, units, conf, iou, i):
    n_pred = units.n_pred[i]
    ref = units.confusion[i].sum(axis=1)
    # Every class keeps its own row in every column, so the rows line up
    # across the figure; a class absent from both sides is left blank.
    present = list(range(len(CLASS_NAMES)))
    total = max(n_pred.sum(), 1)
    for row, c in enumerate(present[::-1]):
        if n_pred[c] == 0 and ref[c] == 0:
            continue
        colour = CLASS_COLOUR[CLASS_NAMES[c]]
        ax.add_patch(plt.Rectangle((-0.17, row - 0.32), 0.09, 0.64, color=colour,
                                   clip_on=False, transform=ax.transData))
        q = iou[i, c] if not np.isnan(iou[i, c]) else 0.0
        if n_pred[c] > 0:
            ax.plot([conf[i, c], q], [row, row], color="#9aa1a8", lw=0.8, zorder=1)
            ax.plot(conf[i, c], row, "o", ms=4.0, color=colour, mec=INK, mew=0.4, zorder=3)
            share = 100 * n_pred[c] / total
            text = f"{share:.1f}%" if share >= 0.1 else "<0.1%"
        else:
            text = "not predicted"
        ax.plot(q, row, "D", ms=3.8, mfc="none", mec=INK, mew=0.8, zorder=4)
        ax.text(1.03, row, text, va="center", ha="left", fontsize=5.8,
                transform=ax.get_yaxis_transform())
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.7, len(present) - 0.3)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1.0])
    ax.tick_params(axis="x", labelsize=6.2)
    ax.set_xlabel("Confidence, IoU", fontsize=6.4, labelpad=1.5)
    ax.text(1.03, len(present) - 0.45, "Share", va="bottom", ha="left",
            fontsize=5.8, fontweight="bold", transform=ax.get_yaxis_transform())
    ax.grid(axis="y", visible=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw(cases, name, stats):
    n = len(cases)
    fig = plt.figure(figsize=(COL_WIDE, COL_WIDE * (0.70 if n < 5 else 0.60)))
    grid = fig.add_gridspec(3, n, height_ratios=[1, 1, 1.15], hspace=0.14,
                            wspace=0.62, left=0.075, right=0.93, top=0.87, bottom=0.15)
    drawn = set()
    first = []
    for col, (region, uid, path) in enumerate(cases):
        units, quality, conf, iou, rank, index = stats[region]
        i = index[uid]
        cloud = np.load(path, allow_pickle=True)
        for row, field in enumerate(("reference", "prediction")):
            ax = fig.add_subplot(grid[row, col])
            image, labels = label_image(cloud, field, worst_patch(cloud))
            drawn.update(np.unique(labels).tolist())
            ax.imshow(image, origin="lower", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for side in ax.spines.values():
                side.set_linewidth(0.5)
            if col == 0:
                first.append(ax)
                ax.set_ylabel(("Reference", "Prediction")[row], fontsize=7.2)
                if row == 0:
                    # 10 m scale bar; the raster cell is CELL metres, north up.
                    h, w = image.shape[:2]
                    x0, y0 = 0.06 * w, 0.07 * h
                    ax.plot([x0, x0 + 10 / CELL], [y0, y0], color="white", lw=2.4,
                            solid_capstyle="butt")
                    ax.plot([x0, x0 + 10 / CELL], [y0, y0], color=INK, lw=1.2,
                            solid_capstyle="butt")
                    ax.text(x0 + 5 / CELL, y0 + 0.04 * h, "10 m", ha="center",
                            va="bottom", fontsize=5.6, color=INK,
                            bbox=dict(facecolor="white", alpha=0.75, lw=0, pad=0.6))
            if row == 0:
                ax.set_title(f"{region}\ntile mIoU {quality[i]:.2f}\n"
                             f"score rank {rank[i]} of {units.n_units}",
                             fontsize=6.6, color=DOMAIN_COLOUR[region], pad=3)
        ax = fig.add_subplot(grid[2, col])
        class_panel(ax, units, conf, iou, i)
        if col == 0:
            first.append(ax)
            ax.text(-0.42, 0.5, "Per class", rotation=90, va="center", ha="center",
                    fontsize=7.2, transform=ax.transAxes)
    for letter, ax0 in zip("abc", first):
        y = ax0.get_position().y1
        fig.text(0.0, y, f"({letter})", fontsize=8.5, fontweight="bold", va="top")
    classes = list(CLASS_NAMES)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=4.0, color=CLASS_COLOUR[c])
               for c in classes]
    handles += [plt.Line2D([], [], marker="o", ls="", ms=4.0, color="#6b7178", mec=INK, mew=0.4),
                plt.Line2D([], [], marker="D", ls="", ms=3.8, mfc="none", mec=INK, mew=0.8)]
    labels = [CLASS_LABEL[c] for c in classes] + ["class confidence", "class IoU"]
    fig.legend(handles, labels, fontsize=6.2, ncol=5,
               loc="lower center", bbox_to_anchor=(0.5, 0.0), handletextpad=0.3,
               columnspacing=1.0, frameon=False)
    save(fig, name, FIG)


def main() -> int:
    apply_style()
    stats, chosen = {}, {"recovered": [], "missed": []}
    for region in FOLDS:
        stats[region] = tile_statistics(region)
        labels, _ = gallery.classify(region)
        for kind in chosen:
            for path in sorted(gallery.CLOUDS.glob(f"{region}_*.npz")):
                if labels.get(path.stem) == kind:
                    chosen[kind].append((region, path.stem, path))
                    break
    draw(chosen["recovered"], "fig_cases_recovered", stats)
    draw(chosen["missed"], "fig_cases_missed", stats)
    for kind, cases in chosen.items():
        print(kind, [(r, u[-13:]) for r, u, _ in cases])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
