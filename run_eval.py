"""Grid search over the classifier's hyperparameters K and SCALE (dev only, not part of the submission).

For every (k, scale) it reports the mean AUC-ROC of classifier.score_dataset:
    LOO  : leave-one-out on the training set; the held-out dataset is cut to its first
           LOO_READS reads to mimic the size of real test samples.
    TEST : training set -> test set (only if --test and --truth are given).

FASTA files are read once per k, at the smallest scale; coarser scales are taken from
that sketch (FracMinHash sketches are nested). With --cache, sketches are also saved to disk.

    python3 run_eval.py --train train1_data.tsv --test test1_data.tsv \
        --truth test1_ground_truth.tsv --k 16 21 31 --scale 200 500 1000
"""
import argparse
import hashlib
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

import classifier as C

LOO_READS = 100_000


def sketch(path, k, scale, max_reads, cache_dir):
    """classifier.make_sketch, optionally cached as .npz in cache_dir."""
    if cache_dir is None:
        return C.make_sketch(path, k=k, scale=scale, max_reads=max_reads)
    key = f"{os.path.abspath(path)}|{k}|{scale}|{C.SEED}|{max_reads}"
    cache_file = os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest()[:16] + ".npz")
    if os.path.exists(cache_file):
        data = np.load(cache_file)
        return C.Sketch(data["hashes"], data["counts"], int(data["n_kmers"]), int(data["n_reads"]))
    sk = C.make_sketch(path, k=k, scale=scale, max_reads=max_reads)
    np.savez(cache_file, hashes=sk.hashes, counts=sk.counts, n_kmers=sk.n_kmers, n_reads=sk.n_reads)
    return sk


def thin(sk, scale):
    """Sketch at a coarser scale: keep only hashes below 2^64 / scale."""
    keep = sk.hashes < np.uint64(min(2**64 - 1, 2**64 // scale))
    return C.Sketch(sk.hashes[keep], sk.counts[keep], sk.n_kmers, sk.n_reads)


def mean_auc(scores, labels, classes):
    """Mean per-class AUC-ROC, as in the course's evaluate.py."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    aucs = []
    for col, cls in enumerate(classes):
        y_true = labels == cls
        if 0 < y_true.sum() < y_true.size:
            aucs.append(roc_auc_score(y_true, scores[:, col]))
    return float(np.mean(aucs)) if aucs else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="training TSV file")
    parser.add_argument("--test", help="testing TSV file")
    parser.add_argument("--truth", help="ground truth TSV file for --test")
    parser.add_argument("--k", type=int, nargs="+", default=[C.K])
    parser.add_argument("--scale", type=int, nargs="+", default=[C.SCALE])
    parser.add_argument("--cache", help="directory for cached sketches (default: no caching)")
    args = parser.parse_args()
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)

    train_rows = C.read_tsv(args.train)
    train_files = [C.resolve_path(row[0], args.train) for row in train_rows]
    train_labels = [row[1] for row in train_rows]
    classes = sorted(set(train_labels))

    test_files, test_labels = [], []
    if args.test and args.truth:
        truth_by_file = {row[0]: row[1] for row in C.read_tsv(args.truth)}
        test_rows = C.read_tsv(args.test)
        test_files = [C.resolve_path(row[0], args.test) for row in test_rows]
        test_labels = [truth_by_file[row[0]] for row in test_rows]

    print(f"{len(train_files)} training, {len(test_files)} test datasets, classes: {classes}")
    print(f"{'k':>3} {'scale':>6} {'LOO':>6} {'TEST':>6}")
    base_scale = min(args.scale)
    for k in args.k:
        start = time.time()
        full_train = [sketch(f, k, base_scale, None, args.cache) for f in train_files]
        cut_train = [sketch(f, k, base_scale, LOO_READS, args.cache) for f in train_files]
        full_test = [sketch(f, k, base_scale, None, args.cache) for f in test_files]

        for scale in sorted(args.scale):
            refs = [thin(sk, scale) for sk in full_train]
            held_out = [thin(sk, scale) for sk in cut_train]
            queries = [thin(sk, scale) for sk in full_test]

            loo_scores = [
                C.score_dataset(held_out[i], refs[:i] + refs[i + 1:],
                                train_labels[:i] + train_labels[i + 1:], classes)
                for i in range(len(refs))
            ]
            loo_auc = mean_auc(loo_scores, train_labels, classes)

            test_auc = float("nan")
            if queries:
                test_scores = [C.score_dataset(q, refs, train_labels, classes) for q in queries]
                test_auc = mean_auc(test_scores, test_labels, classes)

            print(f"{k:>3} {scale:>6} {loo_auc:6.3f} {test_auc:6.3f}   ({time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
