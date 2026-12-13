#!/usr/bin/env python3
"""Assignment 2: metagenomics sample classification (ADG 2026/27).

Usage:
    python3 classifier.py training_data.tsv testing_data.tsv output.tsv

Pipeline
    1. every FASTA dataset  -> sketch (FracMinHash of canonical k-mers, with counts)
    2. test sketch vs. training sketches -> similarity -> score per class
    3. write TSV: fasta_file <tab> score(class_1) <tab> score(class_2) ...

Everything (k-mer extraction, sketching) is written from scratch on top of NumPy
and mmh3; no k-mer / minimizer / sketching libraries are used.

Scoring: class-specificity (IDF) weighted containment of the test sketch in the training sketches,
normalised over classes (see run_eval.py for the experiments behind the choice of K, SCALE and scoring).
"""
import csv
import gzip
import os
import sys
import time
from itertools import islice

import mmh3
import numpy as np

# ----------------------------------------------------------------------------
# parameters (to be tuned)
# ----------------------------------------------------------------------------
K = 21                  # k-mer length, 1 <= K <= 32 (2 bits per base in uint64)
SCALE = 500             # FracMinHash: keep ~1/SCALE of all k-mers (by hash value).
                        # Memory: 40 training sketches * 130M/SCALE * 16 B (SCALE=50 -> 1.6 GB!)
CHUNK_READS = 5000      # reads processed at once (5k reads -> ~110 MB peak RSS)
SEED = 42               # 32-bit seed for mmh3.hash64

U64 = np.uint64


def log(*args):
    print(*args, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------
def resolve_path(name, tsv_path):
    """File names in TSV are relative to the cwd; fall back to the TSV's directory."""
    if os.path.isabs(name) or os.path.exists(name):
        return name
    alt = os.path.join(os.path.dirname(os.path.abspath(tsv_path)), name)
    return alt if os.path.exists(alt) else name


def read_tsv(path):
    """Return list of rows (lists of str) without the header line."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh, delimiter="\t"))
    return [r for r in rows[1:] if r and r[0].strip()]


# base -> 2-bit code (A=0, C=1, G=2, T=3, complement = 3 - code); anything else
# (N, newline, ...) -> 4 = "invalid", it breaks every k-mer that contains it.
_LUT = np.full(256, 4, dtype=np.uint8)
for _i, _ch in enumerate(b"ACGT"):
    _LUT[_ch] = _i
for _i, _ch in enumerate(b"acgt"):
    _LUT[_ch] = _i


def iter_code_chunks(path, chunk_reads=CHUNK_READS, max_reads=None):
    """Stream a gzipped FASTA file; yield (codes, n_reads) per chunk.

    codes is a 1-D uint8 array of base codes. Sequences of one chunk are
    concatenated; the '\\n' between them maps to the invalid code, so no k-mer
    can span two reads. max_reads: stop after that many reads (first reads of the file).
    """
    remaining = max_reads
    with gzip.open(path, "rb") as fh:
        while remaining is None or remaining > 0:
            lines = list(islice(fh, 2 * chunk_reads))
            if not lines:
                return
            seqs = [l for l in lines if l[0] != 62]  # 62 == ord('>')
            if remaining is not None:
                seqs = seqs[:remaining]
                remaining -= len(seqs)
            if seqs:
                buf = b"".join(seqs)
                yield _LUT[np.frombuffer(buf, dtype=np.uint8)], len(seqs)


# ----------------------------------------------------------------------------
# k-mers + hashing (vectorised)
# ----------------------------------------------------------------------------
def _hash64(x, seed=SEED):
    """64-bit unsigned MurmurHash3 (mmh3.hash64) on a uint64 array."""
    if x.size == 0:
        return np.empty(0, dtype=np.uint64)
    buf = np.ascontiguousarray(x, dtype="<u8").tobytes()
    h64 = mmh3.hash64
    return np.fromiter(
        (h64(buf[i:i + 8], seed, True, False)[0] for i in range(0, len(buf), 8)),
        dtype=np.uint64,
        count=x.size,
    )


def canonical_kmer_hashes(codes, k=None, seed=SEED, with_mask=False):
    """Hashes of all valid canonical k-mers of a code array (uint64 array).

    Forward k-mer F[i] and reverse-complement R[i] (as 2k-bit integers) are built
    by doubling: a k-mer of length a+b is glued from blocks of length a and b,
        F_{a+b}[i] = F_a[i] << 2b | F_b[i+a]
        R_{a+b}[i] = R_b[i+a] << 2a | R_a[i]
    so only O(log k) array passes are needed instead of k. The canonical k-mer
    is min(F, R).

    with_mask=True (used by downsample.py): return (hashes of ALL n-k+1 windows, boolean mask
    of the valid ones) so that the caller knows the position of every k-mer.
    """
    k = K if k is None else k
    n = codes.size
    if n < k:
        empty = np.empty(0, dtype=np.uint64)
        return (empty, np.empty(0, dtype=bool)) if with_mask else empty

    bad = codes > 3
    c = np.where(bad, 0, codes).astype(np.uint64)

    # --- power-of-two blocks needed for k
    top = 1 << (k.bit_length() - 1)
    blocks = {}                       # p -> (F_p, R_p), only for bits set in k
    Fp, Rp, p = c, U64(3) - c, 1
    if k & 1:
        blocks[1] = (Fp, Rp)
    while p < top:
        m = n - 2 * p + 1
        sh = U64(2 * p)
        Fp, Rp = (Fp[:m] << sh) | Fp[p:p + m], (Rp[p:p + m] << sh) | Rp[:m]
        p *= 2
        if k & p:
            blocks[p] = (Fp, Rp)

    # --- glue blocks (from the largest) into length-k windows
    a = top
    F, R = blocks[top]
    for b in sorted((q for q in blocks if q != top), reverse=True):
        Fb, Rb = blocks[b]
        m = n - (a + b) + 1
        F, R = (F[:m] << U64(2 * b)) | Fb[a:a + m], (Rb[a:a + m] << U64(2 * a)) | R[:m]
        a += b
    assert a == k and F.size == n - k + 1

    # --- windows containing an invalid base are dropped
    cs = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(bad, dtype=np.int32, out=cs[1:])
    ok = (cs[k:] - cs[:-k]) == 0

    canon = np.minimum(F, R)
    if with_mask:
        h = np.zeros(canon.size, dtype=np.uint64)
        h[ok] = _hash64(canon[ok], seed)
        return h, ok
    return _hash64(canon[ok], seed)


# ----------------------------------------------------------------------------
# sketches
# ----------------------------------------------------------------------------
class Sketch:
    """FracMinHash sketch: sorted unique hashes below a threshold + their counts."""

    __slots__ = ("hashes", "counts", "n_kmers", "n_reads")

    def __init__(self, hashes, counts, n_kmers, n_reads):
        self.hashes = hashes      # sorted unique uint64
        self.counts = counts      # int64, occurrences of each hash in the dataset
        self.n_kmers = n_kmers    # all valid k-mers seen (before subsampling by hash)
        self.n_reads = n_reads


def make_sketch(path, k=None, scale=None, seed=SEED, chunk_reads=None, max_reads=None):
    k = K if k is None else k
    scale = SCALE if scale is None else scale
    chunk_reads = CHUNK_READS if chunk_reads is None else chunk_reads
    thr = U64(min((1 << 64) - 1, (1 << 64) // scale))
    parts, cparts = [], []
    n_kmers = n_reads = 0
    for codes, nr in iter_code_chunks(path, chunk_reads, max_reads):
        n_reads += nr
        h = canonical_kmer_hashes(codes, k, seed)
        n_kmers += h.size
        h = h[h < thr]
        if h.size:
            u, cnt = np.unique(h, return_counts=True)
            parts.append(u)
            cparts.append(cnt)
    if not parts:
        return Sketch(np.empty(0, np.uint64), np.empty(0, np.int64), n_kmers, n_reads)
    allh = np.concatenate(parts)
    allc = np.concatenate(cparts)
    u, inv = np.unique(allh, return_inverse=True)
    counts = np.bincount(inv, weights=allc).astype(np.int64)
    return Sketch(u, counts, n_kmers, n_reads)


# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------
def score_dataset(test_sketch, train_sketches, train_labels, classes):
    """Score of every class for one test dataset (higher = more likely).

    For every hash h of the test sketch and every class c let
        frac[c, h] = fraction of the training sketches of class c that contain h.
    A hash is the more informative the fewer classes it occurs in:
        w[h] = log(#classes / #classes with frac > 0)      (0 if it occurs in every class)
    score[c] = sum_h w[h] * frac[c, h] / sum_h w[h]        (IDF-weighted containment),
    finally divided by sum_c score[c]. The last step matters: AUC is computed per class
    *across test datasets*, and a dataset that resembles all classes (e.g. lots of human
    or ubiquitous DNA) would otherwise score high in every column.
    Hashes absent from all training sketches carry no information and are ignored.
    """
    n = len(classes)
    uniform = [1.0 / n] * n
    hq = test_sketch.hashes
    if hq.size == 0 or not train_sketches:
        return uniform
    labels = np.asarray(train_labels)
    hits = np.zeros((len(train_sketches), hq.size), dtype=bool)
    for i, r in enumerate(train_sketches):
        ref = r.hashes
        if ref.size:
            idx = np.searchsorted(ref, hq)
            idx[idx == ref.size] = ref.size - 1
            hits[i] = ref[idx] == hq
    frac = np.array([hits[labels == c].mean(axis=0) if (labels == c).any() else np.zeros(hq.size)
                     for c in classes])                                  # (n_classes, n_hashes)
    n_with = (frac > 0).sum(axis=0)
    seen = n_with > 0
    if not seen.any():
        return uniform
    w = np.log(n / n_with[seen])
    score = (frac[:, seen] * w).sum(axis=1) / max(w.sum(), 1e-12)
    total = score.sum()
    return [float(x) for x in (score / total if total > 0 else uniform)]


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def peak_mem_mb():
    """Peak memory of this process in MB, or None if it cannot be determined."""
    try:
        import resource                       # Linux (KB) / macOS (bytes)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 ** 2) if sys.platform == "darwin" else rss / 1024
    except ImportError:
        try:
            import psutil                     # Windows (optional)
            return psutil.Process().memory_info().peak_wset / 1024 ** 2
        except Exception:
            return None


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    train_tsv, test_tsv, out_tsv = argv[1:4]
    t0 = time.time()

    train_rows = read_tsv(train_tsv)
    train_files = [resolve_path(r[0], train_tsv) for r in train_rows]
    train_classes = [r[1] for r in train_rows]
    classes = sorted(set(train_classes))
    test_names = [r[0] for r in read_tsv(test_tsv)]
    test_files = [resolve_path(n, test_tsv) for n in test_names]

    train_sketches = []
    for f in train_files:
        train_sketches.append(make_sketch(f))
        log(f"[train] {f}: {train_sketches[-1].hashes.size} hashes ({time.time() - t0:.1f}s)")

    with open(out_tsv, "w") as out:
        out.write("\t".join(["fasta_file"] + classes) + "\n")
        for name, f in zip(test_names, test_files):
            sk = make_sketch(f)
            scores = score_dataset(sk, train_sketches, train_classes, classes)
            out.write("\t".join([name] + [f"{s:.8f}" for s in scores]) + "\n")
            log(f"[test] {f}: {sk.hashes.size} hashes ({time.time() - t0:.1f}s)")
    mem = peak_mem_mb()
    log(f"done in {time.time() - t0:.1f}s" + (f", peak memory {mem:.0f} MB" if mem else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
