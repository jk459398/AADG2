#!/usr/bin/env python3
"""Downsampling experiments for the metagenomics classifier.

Usage:
    python3 downsample.py --train train1_data.tsv --test test1_data.tsv --truth test1_ground_truth.tsv

Runs two experiments across multiple ratios and random seeds:
  A: training datasets downsampled to `ratio` of reads, full test datasets
  B: full training datasets, test datasets downsampled to `ratio` of reads

Outputs <out>.csv, <out>.png (if matplotlib is installed), and a summary table.
With --jobs N, the (ratio, seed) runs are executed in N worker processes at once.
"""
import argparse
import csv
import gzip
import os
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import roc_auc_score

import classifier


def downsample_fasta(src_path, dst_path, ratio, rng):
    """Copy a random `ratio` fraction of reads from a gzipped FASTA to another."""
    keep = False
    with gzip.open(src_path, "rb") as fin, gzip.open(dst_path, "wb", compresslevel=1) as fout:
        for line in fin:
            if line.startswith(b">"):
                keep = rng.random() < ratio
            if keep:
                fout.write(line)


def sketch_downsampled(path, ratio, rng, k, scale):
    """Build a classifier sketch from a random `ratio` fraction of reads."""
    if ratio >= 1.0:
        return classifier.make_sketch(path, k=k, scale=scale)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "downsampled.fasta.gz")
        downsample_fasta(path, tmp_path, ratio, rng)
        return classifier.make_sketch(tmp_path, k=k, scale=scale)


def evaluate(test_sketches, train_sketches, train_labels, test_labels, classes):
    """Score test sketches against train sketches and return mean per-class AUC-ROC."""
    scores = np.array([
        classifier.score_dataset(sketch, train_sketches, train_labels, classes)
        for sketch in test_sketches
    ])
    aucs = []
    for col, cls in enumerate(classes):
        y_true = [int(label == cls) for label in test_labels]
        if 0 < sum(y_true) < len(y_true):
            aucs.append(roc_auc_score(y_true, scores[:, col]))
    return float(np.mean(aucs))


def run_one(ratio, seed, train_files, test_files, full_train, full_test,
            train_labels, test_labels, classes, k, scale):
    """One (ratio, seed) run of both experiments; returns (auc_a, auc_b)."""
    rng_a = random.Random(seed)
    sub_train = [sketch_downsampled(f, ratio, rng_a, k, scale) for f in train_files]
    auc_a = evaluate(full_test, sub_train, train_labels, test_labels, classes)

    rng_b = random.Random(seed)
    sub_test = [sketch_downsampled(f, ratio, rng_b, k, scale) for f in test_files]
    auc_b = evaluate(sub_test, full_train, train_labels, test_labels, classes)

    print(f"ratio {ratio:4.2f} seed {seed} | A (train): {auc_a:.4f} | B (test): {auc_b:.4f}", flush=True)
    return auc_a, auc_b


def plot_results(out_path, ratios, summary, num_seeds):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    panels = [
        (axes[0], "A_train_downsampled", "Training data downsampled"),
        (axes[1], "B_test_downsampled", "Test data downsampled"),
    ]
    for ax, exp, title in panels:
        means = [summary[(exp, r)][0] for r in ratios]
        stds = [summary[(exp, r)][1] for r in ratios]
        ax.errorbar(ratios, means, yerr=stds, marker="o", capsize=3)
        ax.axhline(0.75, ls="--", lw=0.8, color="gray")
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xlabel("fraction of reads kept (log scale)")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel(f"average AUC-ROC (mean ± s.d., {num_seeds} seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="training TSV file")
    parser.add_argument("--test", required=True, help="testing TSV file")
    parser.add_argument("--truth", required=True, help="ground truth TSV file")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--k", type=int, default=classifier.K)
    parser.add_argument("--scale", type=int, default=classifier.SCALE)
    parser.add_argument("--out", default="downsample", help="output prefix for .csv and .png")
    parser.add_argument("--jobs", type=int, default=1, help="number of (ratio, seed) runs in parallel (default 1)")
    args = parser.parse_args()

    train_rows = classifier.read_tsv(args.train)
    train_files = [classifier.resolve_path(row[0], args.train) for row in train_rows]
    train_labels = [row[1] for row in train_rows]
    classes = sorted(set(train_labels))

    test_rows = classifier.read_tsv(args.test)
    truth_by_file = {row[0]: row[1] for row in classifier.read_tsv(args.truth)}
    test_files = [classifier.resolve_path(row[0], args.test) for row in test_rows]
    test_labels = [truth_by_file[row[0]] for row in test_rows]

    print("Sketching full training and test datasets...", flush=True)
    full_train = [classifier.make_sketch(f, k=args.k, scale=args.scale) for f in train_files]
    full_test = [classifier.make_sketch(f, k=args.k, scale=args.scale) for f in test_files]
    full_auc = evaluate(full_test, full_train, train_labels, test_labels, classes)

    ratios = sorted(set(args.ratios))
    results = []  # (experiment, ratio, seed, auc)

    for ratio in ratios:
        if ratio >= 1.0:
            for seed in args.seeds:
                results.append(("A_train_downsampled", ratio, seed, full_auc))
                results.append(("B_test_downsampled", ratio, seed, full_auc))
            print(f"ratio {ratio:4.2f} | A (train): {full_auc:.4f} | B (test): {full_auc:.4f}", flush=True)

    runs = [(ratio, seed) for ratio in ratios if ratio < 1.0 for seed in args.seeds]
    shared = (train_files, test_files, full_train, full_test, train_labels, test_labels, classes, args.k, args.scale)
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_one, ratio, seed, *shared) for ratio, seed in runs]
            aucs = [f.result() for f in futures]
    else:
        aucs = [run_one(ratio, seed, *shared) for ratio, seed in runs]

    for (ratio, seed), (auc_a, auc_b) in zip(runs, aucs):
        results.append(("A_train_downsampled", ratio, seed, auc_a))
        results.append(("B_test_downsampled", ratio, seed, auc_b))
    results.sort(key=lambda row: (row[1], row[2]))  # stable: keeps A before B per (ratio, seed)

    csv_path = f"{args.out}.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["experiment", "ratio", "seed", "auc"])
        for exp, ratio, seed, auc in results:
            writer.writerow([exp, ratio, seed, f"{auc:.6f}"])
    print(f"\nSaved CSV: {csv_path}")

    summary = {}
    for exp in ("A_train_downsampled", "B_test_downsampled"):
        for ratio in ratios:
            vals = np.array([auc for e, r, _, auc in results if e == exp and r == ratio])
            summary[(exp, ratio)] = (float(vals.mean()), float(vals.std(ddof=1)) if vals.size > 1 else 0.0)

    print("\nSummary (mean +- s.d. AUC-ROC):")
    print(f"{'ratio':>6}  {'A: train downsampled':>22}  {'B: test downsampled':>22}")
    for ratio in ratios:
        ma, sa = summary[("A_train_downsampled", ratio)]
        mb, sb = summary[("B_test_downsampled", ratio)]
        print(f"{ratio:6.2f}  {ma:13.4f} +- {sa:.4f}  {mb:13.4f} +- {sb:.4f}")

    plot_results(f"{args.out}.png", ratios, summary, len(args.seeds))


if __name__ == "__main__":
    main()
