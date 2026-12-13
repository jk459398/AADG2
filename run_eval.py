"""Evaluation harness (dev only, not part of the submission).

For a grid of (k, scale) and several scoring methods it reports the average AUC-ROC
    LOO  : leave-one-out on the training set. The held-out dataset is cut to its first
           --test-reads reads (default 100k) to mimic the size of real test samples,
           and it is removed from the reference set.
    TEST : training set -> test set (only if --test and --truth are given).
Sketches are cached on disk (the expensive part), so trying a new scoring method or
re-running the grid costs seconds.

Example (small data from the archive; k-mers of 1k reads are scarce, so use small scales):
    python run_eval.py --train train0_data.tsv --test test0_data.tsv \
        --truth test0_ground_truth.tsv --k 12 16 --scale 1 5
Full data (on the students server):
    python run_eval.py --train train1_data.tsv --test test1_data.tsv \
        --truth test1_ground_truth.tsv --k 16 21 --scale 200 500 1000
"""
import argparse
import csv
import hashlib
import os
import sys
import tempfile
import time

import numpy as np
from sklearn.metrics import roc_auc_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..")]   # works with classifier.py next to this file or one level up
import classifier as C  # noqa: E402


# ----------------------------------------------------------------------------
# cached sketches
# ----------------------------------------------------------------------------
CACHE_VERSION = 2   # bump when the sketching code changes, so stale cache entries are not reused


def thin(sk, scale):
    """Sketch at a coarser scale from a finer one: keep hashes below 2^64/scale (FracMinHash is nested)."""
    thr = np.uint64(min((1 << 64) - 1, (1 << 64) // scale))
    keep = sk.hashes < thr
    return C.Sketch(sk.hashes[keep], sk.counts[keep], sk.n_kmers, sk.n_reads)


def cached_sketch(path, k, scale, max_reads, cache_dir):
    """Sketch of a FASTA file, cached in cache_dir.

    The cache key is "<parent dir>/<file name>" (e.g. train1/SRR123_1.fasta.gz) + parameters,
    NOT the absolute path, and a cached sketch is used even if the FASTA file is absent.
    So a cache computed on the server can be copied to another machine and used there.
    """
    name = "/".join(os.path.normpath(path).replace("\\", "/").split("/")[-2:])
    ident = f"v{CACHE_VERSION}|{name}|{k}|{scale}|{C.SEED}|{max_reads}"
    f = os.path.join(cache_dir, hashlib.sha1(ident.encode()).hexdigest()[:16] + ".npz")
    if os.path.exists(f):
        z = np.load(f)
        return C.Sketch(z["h"], z["c"].astype(np.int64), int(z["nk"]), int(z["nr"]))
    if not os.path.exists(path):
        raise SystemExit(f"No cached sketch for {name} (k={k}, scale={scale}, max_reads={max_reads}) "
                         f"and the FASTA file is not available: {path}")
    sk = C.make_sketch(path, k=k, scale=scale, max_reads=max_reads)
    np.savez(f, h=sk.hashes, c=sk.counts.astype(np.uint32), nk=sk.n_kmers, nr=sk.n_reads)
    return sk


# ----------------------------------------------------------------------------
# scoring methods:  (query sketch, reference sketches, reference labels, classes) -> scores
# ----------------------------------------------------------------------------
def containment(query, ref):
    """Fraction of query hashes present in ref (both sorted unique arrays)."""
    if query.size == 0 or ref.size == 0:
        return 0.0
    idx = np.searchsorted(ref, query)
    idx[idx == ref.size] = ref.size - 1
    return float((ref[idx] == query).mean())


def _aggregate(sims, labels, classes, how):
    out = []
    for c in classes:
        s = np.sort(sims[labels == c])[::-1]
        if s.size == 0:
            out.append(0.0)
        elif how == "mean":
            out.append(float(s.mean()))
        elif how == "max":
            out.append(float(s[0]))
        else:  # top2
            out.append(float(s[:2].mean()))
    return out


def make_method(how):
    def method(q, refs, labels, classes):
        sims = np.array([containment(q.hashes, r.hashes) for r in refs])
        return _aggregate(sims, labels, classes, how)
    return method


def rownorm(method):
    """Divide the class scores of one sample by their sum.

    AUC is computed per class *across samples*, so a sample that resembles every
    class (e.g. lots of human or ubiquitous-bacteria DNA) would otherwise get high
    scores in every column. Row normalisation turns scores into 'share of similarity'.
    """
    def wrapped(q, refs, labels, classes):
        s = np.asarray(method(q, refs, labels, classes), dtype=float)
        tot = s.sum()
        return s / tot if tot > 0 else s
    return wrapped


def make_idf(agg):
    """IDF-weighted containment; agg decides how the reference sketches of a class are combined.

    w[h] = log(#classes / #classes in which h occurs) as before (class "occurs" = any reference has it).
      mean : per class, fraction of its references containing h        (original idf_containment)
      any  : per class, 1 if any reference contains h                  (union of the class' references)
      nn   : per class, the best single reference: max over references of the IDF-weighted
             containment of the query in that reference (nearest neighbour; no dilution by the
             other references and no dependence on the number of references)
    """
    def method(q, refs, labels, classes):
        hq = q.hashes
        if hq.size == 0:
            return [0.0] * len(classes)
        hits = np.zeros((len(refs), hq.size), dtype=bool)
        for i, r in enumerate(refs):
            if r.hashes.size:
                idx = np.searchsorted(r.hashes, hq)
                idx[idx == r.hashes.size] = r.hashes.size - 1
                hits[i] = r.hashes[idx] == hq
        present = np.array([hits[labels == c].any(axis=0) if (labels == c).any() else np.zeros(hq.size, bool)
                            for c in classes])                       # (n_classes, n_hashes)
        n_with = present.sum(axis=0)
        seen = n_with > 0
        if not seen.any():
            return [0.0] * len(classes)
        w = np.log(len(classes) / n_with[seen])
        denom = max(w.sum(), 1e-12)
        if agg == "any":
            return list((present[:, seen] * w).sum(axis=1) / denom)
        if agg == "mean":
            frac = np.array([hits[labels == c].mean(axis=0) if (labels == c).any() else np.zeros(hq.size)
                             for c in classes])
            return list((frac[:, seen] * w).sum(axis=1) / denom)
        per_ref = (hits[:, seen] * w).sum(axis=1) / denom             # (n_refs,)
        return [float(per_ref[labels == c].max()) if (labels == c).any() else 0.0 for c in classes]
    return method


idf_containment = make_idf("mean")


METHODS = {
    "containment_mean": make_method("mean"),
    "containment_max": make_method("max"),
    "containment_top2": make_method("top2"),
    "containment_mean_norm": rownorm(make_method("mean")),
    "containment_max_norm": rownorm(make_method("max")),
    "idf": idf_containment,
    "idf_norm": rownorm(idf_containment),
    "idf_any_norm": rownorm(make_idf("any")),
    "idf_nn_norm": rownorm(make_idf("nn")),
}


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def mean_auc(score_matrix, truth_labels, classes):
    """Same as the course's evaluate.py: AUC per class, averaged over classes that have both labels."""
    aucs = []
    for j, c in enumerate(classes):
        y = (np.asarray(truth_labels) == c).astype(int)
        if 0 < y.sum() < y.size:
            aucs.append(roc_auc_score(y, score_matrix[:, j]))
    return float(np.mean(aucs)) if aucs else float("nan"), aucs


def read_rows(path):
    with open(path, newline="") as fh:
        return [r for r in list(csv.reader(fh, delimiter="\t"))[1:] if r and r[0].strip()]


def filter_counts(sk, m):
    """Keep only hashes seen at least m times in the dataset (m <= 1: no filtering).

    Singletons are dominated by sequencing errors and rare organisms; k-mers seen >= 2 times
    come mostly from abundant organisms, so coincidental matches between samples are rarer.
    """
    if m <= 1:
        return sk
    keep = sk.counts >= m
    return C.Sketch(sk.hashes[keep], sk.counts[keep], sk.n_kmers, sk.n_reads)


def strat_auc(S, labels, classes, mask):
    """AUC per class where positives are only the samples in `mask` (negatives: all other-class samples)."""
    aucs = []
    for j, c in enumerate(classes):
        pos = (labels == c) & mask
        neg = labels != c
        if pos.sum() == 0 or neg.sum() == 0:
            continue
        idx = pos | neg
        aucs.append(roc_auc_score(pos[idx].astype(int), S[idx, j]))
    return float(np.mean(aucs)) if aucs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test")
    ap.add_argument("--truth", help="ground truth TSV for the test set (class in column 2)")
    ap.add_argument("--k", type=int, nargs="+", default=[C.K])
    ap.add_argument("--scale", type=int, nargs="+", default=[C.SCALE])
    ap.add_argument("--test-reads", type=int, default=100_000,
                    help="size of held-out samples in LOO (first N reads); 0 = use the whole dataset, no cutting")
    ap.add_argument("--filters", nargs="+", default=["1,1"], metavar="Q,R",
                    help="min. count of a hash in the query (Q) and in reference sketches (R), e.g. 1,1 2,1 2,2")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "adg_cache"))
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    filters = [tuple(int(x) for x in f.split(",")) for f in args.filters]

    tr = read_rows(args.train)
    tr_files = [os.path.abspath(C.resolve_path(r[0], args.train)) for r in tr]   # abs: immune to cwd changes
    tr_labels = np.array([r[1] for r in tr])
    classes = sorted(str(c) for c in set(tr_labels))

    te_files = te_labels = seen_mask = None
    if args.test and args.truth:
        te_rows = read_rows(args.test)
        truth_rows = {r[0]: r for r in read_rows(args.truth)}
        te_files = [os.path.abspath(C.resolve_path(r[0], args.test)) for r in te_rows]
        te_labels = np.array([truth_rows[r[0]][1] for r in te_rows])
        # is the sampling station (city + line, column 4) of a test sample also present in training?
        if all(len(r) > 3 for r in tr) and all(len(truth_rows[r[0]]) > 3 for r in te_rows):
            tr_stations = {(r[1], r[3]) for r in tr}
            seen_mask = np.array([(truth_rows[r[0]][1], truth_rows[r[0]][3]) in tr_stations for r in te_rows])
            print(f"test samples from a station that is in training: {int(seen_mask.sum())} of {seen_mask.size}")

    print(f"{len(tr_files)} training datasets, classes: {classes}")
    print(f"{'k':>3} {'scale':>6} {'q,r':>5} {'method':<22} {'LOO':>6} {'TEST':>6} {'seen':>6} {'new':>6}   "
          f"(TEST 'seen'/'new': positives only from stations in/not in training)")
    base = min(args.scale)      # FracMinHash sketches are nested: sketch(scale) = subset of sketch(base)
    for k in args.k:            # -> read the FASTA files once per k, at the smallest scale of the grid
        t = time.time()
        full0 = [cached_sketch(f, k, base, None, args.cache) for f in tr_files]
        cut0 = full0 if args.test_reads <= 0 else \
            [cached_sketch(f, k, base, args.test_reads, args.cache) for f in tr_files]
        tst0 = [cached_sketch(f, k, base, None, args.cache) for f in te_files] if te_files else None
        for scale in args.scale:
            for qc, rc in filters:
                full = [filter_counts(thin(s, scale), rc) for s in full0]
                cut = [filter_counts(thin(s, scale), qc) for s in cut0]
                tst = [filter_counts(thin(s, scale), qc) for s in tst0] if tst0 is not None else None
                med = int(np.median([s.hashes.size for s in full]))
                for name in args.methods:
                    method = METHODS[name]
                    # leave-one-out
                    loo = np.array([
                        method(cut[i], [full[j] for j in range(len(full)) if j != i],
                               np.delete(tr_labels, i), classes)
                        for i in range(len(full))
                    ])
                    loo_auc, _ = mean_auc(loo, tr_labels, classes)
                    # train -> test
                    te_auc = a_seen = a_new = float("nan")
                    if tst is not None:
                        S = np.array([method(q, full, tr_labels, classes) for q in tst])
                        te_auc, _ = mean_auc(S, te_labels, classes)
                        if seen_mask is not None:
                            a_seen = strat_auc(S, te_labels, classes, seen_mask)
                            a_new = strat_auc(S, te_labels, classes, ~seen_mask)
                    print(f"{k:>3} {scale:>6} {f'{qc},{rc}':>5} {name:<22} {loo_auc:6.3f} {te_auc:6.3f} "
                          f"{a_seen:6.3f} {a_new:6.3f}   ({med} hashes in ref., {time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
