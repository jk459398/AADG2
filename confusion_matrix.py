#!/usr/bin/env python3
"""Confusion matrix of the cities (dev only, not part of the submission).

    python3 confusion_matrix.py output.tsv test1_ground_truth.tsv --out confusion

Left panel : top-1 confusion matrix (rows = true city, columns = city with the highest score),
             number of test datasets in each cell.
Right panel: mean classifier score per (true city, scored city). Scores in output.tsv are
             normalised per row, so each row shows how a city's samples spread their score.
Writes <out>.png, <out>_counts.csv and <out>_mean_scores.csv.
"""
import argparse
import csv

import numpy as np

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
# sequential blue ramp (light -> dark), starting at the surface for "zero"
BLUE_RAMP = [SURFACE, "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def read(path):
    with open(path, newline="") as fh:
        return [row for row in csv.reader(fh, delimiter="\t") if row]


def load(out_path, truth_path):
    out, gt = read(out_path), read(truth_path)
    classes = out[0][1:]
    names = [row[0] for row in out[1:]]
    scores = np.array([[float(x) for x in row[1:]] for row in out[1:]])
    truth = {row[0]: row[1] for row in gt[1:]}
    true = np.array([truth[name] for name in names])
    return classes, scores, true


def matrices(classes, scores, true):
    idx = {c: i for i, c in enumerate(classes)}
    n = len(classes)
    counts = np.zeros((n, n), dtype=int)
    for t, p in zip(true, scores.argmax(axis=1)):
        counts[idx[t], p] += 1
    mean_scores = np.full((n, n), np.nan)
    for c, i in idx.items():
        rows = true == c
        if rows.any():
            mean_scores[i] = scores[rows].mean(axis=0)
    return counts, mean_scores


def write_csv(path, classes, matrix, fmt):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["true \\ predicted"] + classes)
        for c, row in zip(classes, matrix):
            writer.writerow([c] + [fmt(x) for x in row])


def print_matrix(title, classes, matrix, fmt):
    w = max(len(c) for c in classes) + 1
    print(title)
    print(" " * w + "".join(f"{c[:9]:>10}" for c in classes))
    for c, row in zip(classes, matrix):
        print(f"{c:<{w}}" + "".join(f"{fmt(x):>10}" for x in row))
    print()


def heatmap(ax, matrix, classes, title, cmap, fmt, vmax, support):
    import matplotlib.colors as mcolors

    norm = mcolors.Normalize(vmin=0, vmax=vmax)
    im = ax.imshow(matrix, cmap=cmap, norm=norm)
    n = len(classes)
    for i in range(n):
        for j in range(n):
            v = matrix[i, j]
            if np.isnan(v):
                continue
            # dark ink on light cells, white on dark cells
            ink = "#ffffff" if norm(v) > 0.55 else TEXT_PRIMARY
            weight = "bold" if i == j else "normal"
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=9, color=ink, fontweight=weight)
    # 2px surface gaps between cells
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0, colors=TEXT_SECONDARY)
    ax.set_xticks(range(n))
    ax.set_xticklabels(classes, rotation=40, ha="right", color=TEXT_PRIMARY)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{c} (n={s})" for c, s in zip(classes, support)], color=TEXT_PRIMARY)
    ax.set_xlabel("predicted / scored city", color=TEXT_SECONDARY)
    ax.set_ylabel("true city", color=TEXT_SECONDARY)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def plot(path, classes, counts, mean_scores, suptitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    cmap = mcolors.LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
    support = counts.sum(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), facecolor=SURFACE)
    for ax, matrix, title, fmt, vmax in (
        (axes[0], counts.astype(float), "Top-1 prediction (number of test datasets)",
         lambda v: f"{int(v)}", max(1, counts.max())),
        (axes[1], mean_scores, "Mean normalised score",
         lambda v: f"{v:.2f}", np.nanmax(mean_scores)),
    ):
        im = heatmap(ax, matrix, classes, title, cmap, fmt, vmax, support)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(colors=TEXT_SECONDARY, length=0)
    fig.suptitle(suptitle, color=TEXT_PRIMARY, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved plot: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="classifier output TSV")
    parser.add_argument("truth", help="ground truth TSV")
    parser.add_argument("--out", default="confusion", help="output prefix (default: confusion)")
    parser.add_argument("--title", default="", help="figure title")
    args = parser.parse_args()

    classes, scores, true = load(args.output, args.truth)
    counts, mean_scores = matrices(classes, scores, true)
    acc = np.trace(counts) / counts.sum()

    print_matrix("Top-1 confusion matrix (rows: true, columns: predicted)", classes, counts, str)
    print_matrix("Mean normalised score (rows: true, columns: scored city)", classes, mean_scores,
                 lambda v: f"{v:.3f}")
    print(f"Top-1 accuracy: {acc:.3f} ({np.trace(counts)}/{counts.sum()})")

    write_csv(f"{args.out}_counts.csv", classes, counts, str)
    write_csv(f"{args.out}_mean_scores.csv", classes, mean_scores, lambda v: f"{v:.6f}")
    title = args.title or f"City confusion matrix, top-1 accuracy {acc:.2f}"
    plot(f"{args.out}.png", classes, counts, mean_scores, title)


if __name__ == "__main__":
    main()
