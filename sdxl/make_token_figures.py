"""Figures for the attention-guided token selection experiments.

    python make_token_figures.py ablation_results/token_select/a100

Writes into <dir>/figures/:
  frontier.png    speedup vs. edit-region PSNR for every policy family, one panel per edit size
  delta_vs_k.png  paired edit-region PSNR gain of attention over random / nearest / reverse, vs. k
  grid_p<i>.png   qualitative outputs (needs <dir>/images)
  selection.png   which 16x16 tokens each policy recomputes (needs selection_*.npz from dump_selection.py)
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from make_token_tables import Results, read  # noqa: E402

# validated categorical order (validate_palette.js, light surface): fixed slot per family
FAM = [
    ("attn", "Attention top-k (ours)", "#257de0", "o"),
    ("random", "Random k", "#f47230", "s"),
    ("sige_tile", "SIGE attention tiles 2 / 4 / 8", "#00b894", "X"),
]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def family_points(R, ratio, fam):
    if fam in ("tiletok", "sige_tile"):
        ms = ["%s%d" % (fam, b) for b in (2, 4, 8)]
    else:
        ms = ["exact"] + ["%s_k%d" % (fam, k) for k in R.ks]
    pts = [(mean(R.vals(ratio, m, "speedup")), mean(R.vals(ratio, m, "psnr_vs_dense")), m) for m in ms if R.n(ratio, m)]
    return pts


def frontier(R, out):
    n = len(R.ratios)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6), squeeze=False)
    for ax, ratio in zip(axes[0], R.ratios):
        for fam, label, color, mk in FAM:
            pts = family_points(R, ratio, fam)
            if not pts:
                continue
            x, y, ms = zip(*pts)
            ax.plot(x, y, "-", color=color, lw=2, marker=mk, ms=8, mec="white", mew=1.5, label=label, zorder=3)
            if fam == "attn":
                for xi, yi, m in pts:
                    k = "0" if m == "exact" else m.split("_k")[1]
                    ax.annotate("k=" + k, (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=7, color=INK2)
            if fam in ("sige_tile",):
                for xi, yi, m in pts:
                    ax.annotate("b=" + m[-1], (xi, yi), textcoords="offset points", xytext=(5, -10), fontsize=7,
                                color=INK2)
        conv = R.vals(ratio, "sige_conv", "psnr_vs_dense")
        if conv:
            ax.axhline(mean(conv), color=INK2, lw=1, ls="--", zorder=1)
            ax.annotate("SIGE conv only (transformers dense)", (ax.get_xlim()[0], mean(conv)), fontsize=7,
                        color=INK2, xytext=(4, 3), textcoords="offset points")
        ax.set_title("%d%% edit" % round(100 * ratio), color=INK, loc="left")
        ax.set_xlabel("Speedup vs. dense SDXL (one CFG U-Net call)")
        ax.set_ylabel("PSNR vs. dense SDXL (dB)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=180)
    plt.close(fig)


def delta_vs_k(R, out):
    n = len(R.ratios)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.2), squeeze=False, sharey=True)
    for ax, ratio in zip(axes[0], R.ratios):
        ax.axhline(0, color=INK2, lw=1)
        for j, (fam, label, color, mk) in enumerate(FAM[1:2]):
            xs, ys, es = [], [], []
            for k in R.ks:
                d = R.paired(ratio, "attn_k%d" % k, "%s_k%d" % (fam, k), "psnr_region")
                if d:
                    xs.append(k * (1 + 0.06 * (j - 1)))
                    ys.append(np.mean(d))
                    es.append(np.std(d) / np.sqrt(len(d)))
            if xs:
                ax.errorbar(xs, ys, yerr=es, color=color, marker=mk, ms=7, mec="white", mew=1.2, lw=2, capsize=3,
                            label="vs. " + label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(R.ks)
        ax.set_xticklabels([str(k) for k in R.ks])
        ax.set_title("%d%% edit" % round(100 * ratio), color=INK, loc="left")
        ax.set_xlabel("k (extra 16×16 tokens)")
    axes[0][0].set_ylabel("Δ edit-region PSNR, attention − baseline (dB)")
    axes[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Gain of attention-guided picking at equal token budget (paired by prompt, mean ± s.e.)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def grids(d, R, outdir, ratio=0.1, k=32):
    img = os.path.join(d, "images")
    cols = [("edited", "Input (edited)"), ("dense", "Dense SDXL"), ("sige_tile4", "SIGE tiles 4"),
            ("exact", "Edit mask only"), ("attn_k%d" % k, "Attention k=%d" % k), ("random_k%d" % k, "Random k=%d" % k),
            ("near_k%d" % k, "Nearest k=%d" % k), ("attn_k64", "Attention k=64")]
    prompts = sorted({int(r["prompt"]) for r in R.rows})
    for ratio in R.ratios:
        rows = [p for p in prompts if os.path.exists(os.path.join(img, "p%d_r%.2f_dense.png" % (p, ratio)))]
        if not rows:
            continue
        fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.9 * len(cols), 2.0 * len(rows)), squeeze=False)
        for i, p in enumerate(rows):
            for j, (m, title) in enumerate(cols):
                ax = axes[i][j]
                ax.axis("off")
                path = os.path.join(img, "p%d_r%.2f_%s.png" % (p, ratio, m))
                if os.path.exists(path):
                    ax.imshow(Image.open(path))
                if i == 0:
                    ax.set_title(title, fontsize=8, color=INK)
                if m not in ("edited", "dense"):
                    v = R.vals(ratio, m, "psnr_region")
                    rr = [r for r in R.by.get((ratio, m), []) if int(r["prompt"]) == p]
                    if rr and rr[0].get("psnr_region"):
                        ax.text(4, 500, "%.1f dB" % float(rr[0]["psnr_region"]), fontsize=7, color="white",
                                bbox=dict(facecolor="black", alpha=0.6, lw=0, pad=1.5))
        fig.suptitle("SDEdit outputs, %d%% edit (label: PSNR in edit region vs. dense)" % round(100 * ratio),
                     fontsize=9, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "grid_r%.2f.png" % ratio), dpi=110)
        plt.close(fig)


def selection(d, outdir):
    files = sorted(glob.glob(os.path.join(d, "selection_p*_r0.10.npz")))
    if not files:
        return
    names = [("score_attn", "Attention to edit (score)"), ("attn", "Attention top-k"),
             ("attnrev", "Reverse top-k"), ("random", "Random k"), ("near", "Nearest k"), ("tiletok", "Tiles 4")]
    fig, axes = plt.subplots(len(files), len(names) + 1, figsize=(1.8 * (len(names) + 1), 1.9 * len(files)),
                             squeeze=False)
    for i, fpath in enumerate(files):
        z = np.load(fpath)
        p = int(os.path.basename(fpath).split("_")[1][1:])
        orig = os.path.join(d, "images", "p%d_r0.10_edited.png" % p)
        ax = axes[i][0]
        ax.axis("off")
        if os.path.exists(orig):
            ax.imshow(Image.open(orig).resize((256, 256)))
        if i == 0:
            ax.set_title("Edited input", fontsize=8)
        m = z["mask16"].astype(bool)
        for j, (key, title) in enumerate(names):
            ax = axes[i][j + 1]
            ax.set_xticks([])
            ax.set_yticks([])
            if key == "score_attn":
                s = z["middle_score_attn"].copy()
                s[m] = np.nan
                ax.imshow(s, cmap="Blues")
            else:
                sel = z["middle_" + key].astype(bool)
                rgb = np.ones((16, 16, 3))
                rgb[sel & ~m] = matplotlib.colors.to_rgb("#257de0")
                rgb[m] = matplotlib.colors.to_rgb("#191919")
                ax.imshow(rgb)
            ax.contour(m.astype(float), levels=[0.5], colors=["#ec4647"], linewidths=1)
            if i == 0:
                ax.set_title(title, fontsize=8)
    fig.suptitle("16×16 tokens recomputed (black = edit mask, blue = extra tokens), reference pass at the middle "
                 "SDEdit step", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "selection.png"), dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    args = p.parse_args()
    outdir = os.path.join(args.dir, "figures")
    os.makedirs(outdir, exist_ok=True)
    R = Results(read(os.path.join(args.dir, "results.csv")))
    frontier(R, os.path.join(outdir, "frontier.png"))
    delta_vs_k(R, os.path.join(outdir, "delta_vs_k.png"))
    grids(args.dir, R, outdir)
    selection(args.dir, outdir)
    print("figures in", outdir)


if __name__ == "__main__":
    main()
