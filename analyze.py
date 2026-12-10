"""Where does the classifier go wrong? (dev only)

    python dev/analyze.py output.tsv test1_ground_truth.tsv

Prints the per-class AUC (as in evaluate.py), the confusion matrix of the top-scoring class
(rows = true city, columns = predicted city) and every misclassified test dataset with its
sampling station, the score of its true class and the rank of its true class (1 = best).
"""
import csv
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score


def read(path):
    with open(path, newline="") as fh:
        return [r for r in csv.reader(fh, delimiter="\t") if r]


def main(out_path, truth_path):
    out, gt = read(out_path), read(truth_path)
    classes = out[0][1:]
    names = [r[0] for r in out[1:]]
    S = np.array([[float(x) for x in r[1:]] for r in out[1:]])
    truth = {r[0]: r for r in gt[1:]}
    true = np.array([truth[n][1] for n in names])
    station = [truth[n][3] if len(truth[n]) > 3 else "" for n in names]

    print("AUC per class:")
    for j, c in enumerate(classes):
        y = (true == c).astype(int)
        if 0 < y.sum() < y.size:
            print(f"  {c:10s} {roc_auc_score(y, S[:, j]):.3f}   ({y.sum()} test datasets)")

    pred = np.array(classes)[S.argmax(axis=1)]
    print(f"\nTop-1 accuracy: {(pred == true).mean():.3f}\n")
    w = max(len(c) for c in classes) + 1
    print("confusion matrix (rows: true, columns: predicted)")
    print(" " * w + "".join(f"{c[:5]:>6}" for c in classes))
    cnt = Counter(zip(true, pred))
    for t in classes:
        print(f"{t:<{w}}" + "".join(f"{cnt.get((t, p), 0):>6}" for p in classes))

    print("\nmisclassified datasets:")
    print(f"  {'true':<10} {'predicted':<10} {'score(true)':>11} {'score(pred)':>11} {'rank':>4}  station / file")
    for i in np.argsort(true, kind="stable"):
        if pred[i] != true[i]:
            j_true = classes.index(true[i])
            rank = 1 + int((S[i] > S[i, j_true]).sum())
            print(f"  {true[i]:<10} {pred[i]:<10} {S[i, j_true]:11.3f} {S[i].max():11.3f} {rank:>4}  "
                  f"{station[i]}  {names[i]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])
