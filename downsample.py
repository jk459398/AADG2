"""Down-sampling experiments (additional items 1 and 2 of the assignment). Dev only.

    python downsample.py --train train1_data.tsv --test test1_data.tsv --truth test1_ground_truth.tsv \
        --seeds 0 1 2 3 4 --ratios 0.1 0.2 0.3 0.5 0.7 1.0 --cache adg_cache_ds --out downsample

  A: training datasets down-sampled to a fraction r of their reads, test datasets complete
  B: training datasets complete, test datasets down-sampled to a fraction r of their reads

Reads are sampled at random. Every read gets a uniform random number u in [0, 1); the sample of
ratio r consists of the reads with u < r, so the samples of different ratios are nested and ONE pass
over a FASTA file yields the sketches for all ratios at once. This is repeated for several seeds
(= several independent random samples) to estimate the variance.
The AUC is computed with the program's own scoring (classifier.score_dataset), averaged over classes.

Outputs: <out>.csv (every single run), <out>.png (mean +- s.d. over seeds), summary table on stdout.
Sketches are cached per (file, k, scale, seed, ratios), so an interrupted run can simply be restarted.
"""
import argparse
import gzip
import hashlib
import os
import sys
import tempfile
import time
import zlib
from itertools import islice

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import classifier as C  # noqa: E402
from run_eval import mean_auc, read_rows  # noqa: E402


def short_name(path):
    """'<parent dir>/<file name>' -- identifies a dataset independently of where the data live."""
    return "/".join(os.path.normpath(path).replace("\\", "/").split("/")[-2:])


def iter_chunks(path, chunk_reads):
    """Like classifier.iter_code_chunks, but also yields the length of every sequence line
    (including its '\\n'), so that every base can be assigned to its read."""
    with gzip.open(path, "rb") as fh:
        while True:
            lines = list(islice(fh, 2 * chunk_reads))
            if not lines:
                return
            seqs = [l for l in lines if l[0] != 62]
            if seqs:
                lens = np.fromiter((len(l) for l in seqs), dtype=np.int64, count=len(seqs))
                yield C._LUT[np.frombuffer(b"".join(seqs), dtype=np.uint8)], lens


def read_uniforms(seed, name, chunk_index, n_reads):
    """The random number u of every read of a chunk (reproducible, independent of everything else)."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), chunk_index]).random(n_reads)


def multi_ratio_sketches(path, ratios, seed, k, scale, chunk_reads=C.CHUNK_READS):
    """Sketches of random read subsets, one per ratio (nested), from a single pass over the file."""
    name = short_name(path)
    thr = np.uint64(min((1 << 64) - 1, (1 << 64) // scale))
    parts = [[] for _ in ratios]
    cparts = [[] for _ in ratios]
    n_reads = np.zeros(len(ratios), dtype=np.int64)
    for ci, (codes, lens) in enumerate(iter_chunks(path, chunk_reads)):
        u = read_uniforms(seed, name, ci, lens.size)
        for ri, r in enumerate(ratios):
            n_reads[ri] += int((u < r).sum())
        h, ok = C.canonical_kmer_hashes(codes, k, C.SEED, with_mask=True)
        if h.size == 0:
            continue
        sel = np.flatnonzero(ok & (h < thr))                      # window positions kept by FracMinHash
        if sel.size == 0:
            continue
        read_of_base = np.repeat(np.arange(lens.size), lens)       # read index of every base
        u_sel = u[read_of_base[sel]]                               # u of the read each k-mer comes from
        h_sel = h[sel]
        for ri, r in enumerate(ratios):
            m = u_sel < r
            if m.any():
                uu, cc = np.unique(h_sel[m], return_counts=True)
                parts[ri].append(uu)
                cparts[ri].append(cc)
    sketches = []
    for ri in range(len(ratios)):
        if parts[ri]:
            u2, inv = np.unique(np.concatenate(parts[ri]), return_inverse=True)
            counts = np.bincount(inv, weights=np.concatenate(cparts[ri])).astype(np.int64)
        else:
            u2, counts = np.empty(0, np.uint64), np.empty(0, np.int64)
        sketches.append(C.Sketch(u2, counts, 0, int(n_reads[ri])))
    return sketches


def cached_multi(path, ratios, seed, k, scale, cache_dir):
    ident = f"ds2|{short_name(path)}|{k}|{scale}|{C.SEED}|{seed}|{','.join(map(str, ratios))}"
    f = os.path.join(cache_dir, hashlib.sha1(ident.encode()).hexdigest()[:16] + ".npz")
    if os.path.exists(f):
        z = np.load(f)
        return [C.Sketch(z[f"h{i}"], z[f"c{i}"].astype(np.int64), 0, int(z["n"][i])) for i in range(len(ratios))]
    if not os.path.exists(path):
        raise SystemExit(f"No cached sketches for {short_name(path)} (seed {seed}) and the file is missing: {path}")
    sks = multi_ratio_sketches(path, ratios, seed, k, scale)
    arrays = {"n": np.array([s.n_reads for s in sks])}
    for i, s in enumerate(sks):
        arrays[f"h{i}"], arrays[f"c{i}"] = s.hashes, s.counts.astype(np.uint32)
    np.savez(f, **arrays)
    return sks


def auc_of(queries, refs, tr_labels, te_labels, classes):
    S = np.array([C.score_dataset(q, refs, tr_labels, classes) for q in queries])
    return mean_auc(S, te_labels, classes)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--k", type=int, default=C.K)
    ap.add_argument("--scale", type=int, default=C.SCALE)
    ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "adg_cache_ds"))
    ap.add_argument("--out", default="downsample")
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    ratios = sorted(set(args.ratios) | {1.0})
    full = ratios.index(1.0)

    tr = read_rows(args.train)
    tr_files = [os.path.abspath(C.resolve_path(r[0], args.train)) for r in tr]
    tr_labels = np.array([r[1] for r in tr])
    classes = sorted(str(c) for c in set(tr_labels))
    te_rows = read_rows(args.test)
    truth = {r[0]: r[1] for r in read_rows(args.truth)}
    te_files = [os.path.abspath(C.resolve_path(r[0], args.test)) for r in te_rows]
    te_labels = np.array([truth[r[0]] for r in te_rows])

    results = []   # (experiment, ratio, seed, auc)
    t0 = time.time()
    for seed in args.seeds:
        tr_sk = [cached_multi(f, ratios, seed, args.k, args.scale, args.cache) for f in tr_files]
        te_sk = [cached_multi(f, ratios, seed, args.k, args.scale, args.cache) for f in te_files]
        full_tr = [s[full] for s in tr_sk]
        full_te = [s[full] for s in te_sk]
        for ri, r in enumerate(ratios):
            a = auc_of(full_te, [s[ri] for s in tr_sk], tr_labels, te_labels, classes)
            b = auc_of([s[ri] for s in te_sk], full_tr, tr_labels, te_labels, classes)
            results.append(("A_train_downsampled", r, seed, a))
            results.append(("B_test_downsampled", r, seed, b))
            print(f"seed {seed}  ratio {r:4.2f}  A (train down-sampled) {a:.3f}   B (test down-sampled) {b:.3f}"
                  f"   [{time.time() - t0:.0f}s]", flush=True)
        del tr_sk, te_sk, full_tr, full_te

    with open(args.out + ".csv", "w") as fh:
        fh.write("experiment,ratio,seed,auc\n")
        for e, r, s, a in results:
            fh.write(f"{e},{r},{s},{a:.6f}\n")

    # summary
    print("\nmean +- s.d. over seeds (AUC):")
    summary = {}
    for e in ("A_train_downsampled", "B_test_downsampled"):
        for r in ratios:
            v = np.array([a for (ee, rr, _, a) in results if ee == e and rr == r])
            summary[(e, r)] = (v.mean(), v.std(ddof=1) if v.size > 1 else 0.0)
    print(f"{'ratio':>6}  {'A: train down-sampled':>24}  {'B: test down-sampled':>24}")
    for r in ratios:
        ma, sa = summary[("A_train_downsampled", r)]
        mb, sb = summary[("B_test_downsampled", r)]
        print(f"{r:6.2f}  {ma:15.3f} +- {sa:.3f}  {mb:15.3f} +- {sb:.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib is not installed (pip install matplotlib): only the CSV was written.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, e, title in ((axes[0], "A_train_downsampled", "Training data down-sampled"),
                         (axes[1], "B_test_downsampled", "Test data down-sampled")):
        m = np.array([summary[(e, r)][0] for r in ratios])
        s = np.array([summary[(e, r)][1] for r in ratios])
        ax.errorbar(ratios, m, yerr=s, marker="o", capsize=3)
        ax.axhline(0.75, ls="--", lw=0.8, color="gray")
        ax.set_title(title)
        ax.set_xlabel("fraction of reads kept")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("average AUC-ROC (mean $\\pm$ s.d., %d seeds)" % len(args.seeds))
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)
    print(f"\nwritten: {args.out}.csv, {args.out}.png")


if __name__ == "__main__":
    main()
