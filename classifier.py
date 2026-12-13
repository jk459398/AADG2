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
from dataclasses import dataclass
import gzip
import os
import sys
import time
from itertools import islice

import mmh3
import numpy as np

# ----------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------
K = 21                  # k-mer length, 1 <= K <= 32 (2 bits per base in uint64)
SCALE = 500             # FracMinHash: keep ~1/SCALE of all k-mers (by hash value)
CHUNK_READS = 5000      # reads processed at once (keeps peak RAM ~170 MB)
SEED = 42               # 32-bit seed for mmh3.hash64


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
    """Return list of non-empty data rows (lists of str), skipping the header line."""
    with open(path, newline="") as file_handle:
        rows = list(csv.reader(file_handle, delimiter="\t"))
    return [row for row in rows[1:] if row and row[0].strip()]


# Base -> 2-bit code (A=0, C=1, G=2, T=3, complement = 3 - code); anything else
# (N, newline, ...) -> 4 = "invalid", breaking every k-mer that contains it.
_LUT = np.full(256, 4, dtype=np.uint8)
for _code, _upper, _lower in zip(range(4), b"ACGT", b"acgt"):
    _LUT[_upper] = _code
    _LUT[_lower] = _code


def iter_code_chunks(path, chunk_reads=CHUNK_READS, max_reads=None):
    """Stream a gzipped FASTA file; yield (base_codes, num_reads) per chunk.

    base_codes is a 1-D uint8 array of base codes. Sequences in a chunk are
    concatenated; the '\\n' between them maps to the invalid code (4), so no
    k-mer can span two reads. max_reads limits reading to the first N reads.
    """
    remaining_reads = max_reads
    with gzip.open(path, "rb") as fasta_file:
        while remaining_reads is None or remaining_reads > 0:
            lines = list(islice(fasta_file, 2 * chunk_reads))
            if not lines:
                return
            seq_lines = [line for line in lines if not line.startswith(b">")]
            if remaining_reads is not None:
                seq_lines = seq_lines[:remaining_reads]
                remaining_reads -= len(seq_lines)
            if seq_lines:
                raw_chunk = b"".join(seq_lines)
                yield _LUT[np.frombuffer(raw_chunk, dtype=np.uint8)], len(seq_lines)


# ----------------------------------------------------------------------------
# k-mers + hashing (vectorised)
# ----------------------------------------------------------------------------
def _hash64(canonical_kmers, seed=SEED):
    """64-bit unsigned MurmurHash3 (mmh3.hash64) on a uint64 array."""
    if canonical_kmers.size == 0:
        return np.empty(0, dtype=np.uint64)
    raw_bytes = canonical_kmers.astype("<u8", copy=False).tobytes()
    return np.fromiter(
        (
            mmh3.hash64(raw_bytes[offset:offset + 8], seed, signed=False)[0]
            for offset in range(0, len(raw_bytes), 8)
        ),
        dtype=np.uint64,
        count=canonical_kmers.size,
    )


def canonical_kmer_hashes(base_codes, k=K, seed=SEED, with_mask=False):
    """Hash all valid canonical k-mers in a 1-D array of 2-bit base codes.

    Each valid base is encoded as A=0, C=1, G=2, T=3 (so complement = 3 - base);
    any code > 3 (e.g. 'N' or '\\n' separating reads) invalidates every k-mer
    covering that position.

    Forward and reverse-complement k-mers are encoded as base-4 numbers inside
    uint64 integers, and the canonical k-mer is min(forward, revcomp).

    with_mask=True (used by downsample.py): return (hashes of all windows,
    boolean mask of valid windows) so the caller knows each k-mer's position.
    """
    num_bases = base_codes.size
    if num_bases < k:
        empty_hashes = np.empty(0, dtype=np.uint64)
        return (empty_hashes, np.empty(0, dtype=bool)) if with_mask else empty_hashes

    num_windows = num_bases - k + 1
    is_valid = base_codes <= 3
    clean_bases = np.where(is_valid, base_codes, 0).astype(np.uint64)

    forward_kmers = np.zeros(num_windows, dtype=np.uint64)
    revcomp_kmers = np.zeros(num_windows, dtype=np.uint64)
    valid_windows = np.ones(num_windows, dtype=bool)

    for pos in range(k):
        bases_at_pos = clean_bases[pos:pos + num_windows]
        complement_at_pos = np.uint64(3) - bases_at_pos

        # Encode each k-mer as a base-4 number (A=0, C=1, G=2, T=3)
        forward_kmers = forward_kmers * np.uint64(4) + bases_at_pos
        revcomp_kmers = revcomp_kmers + complement_at_pos * np.uint64(4 ** pos)
        valid_windows = np.logical_and(valid_windows, is_valid[pos:pos + num_windows])

    canonical_kmers = np.minimum(forward_kmers, revcomp_kmers)
    if with_mask:
        hashes = np.zeros(num_windows, dtype=np.uint64)
        hashes[valid_windows] = _hash64(canonical_kmers[valid_windows], seed)
        return hashes, valid_windows
    return _hash64(canonical_kmers[valid_windows], seed)


# ----------------------------------------------------------------------------
# sketches
# ----------------------------------------------------------------------------
@dataclass
class Sketch:
    """FracMinHash sketch: sorted unique hashes below a threshold + their counts."""

    hashes: np.ndarray    # sorted unique uint64
    counts: np.ndarray    # int64, occurrences of each hash in the dataset
    n_kmers: int          # all valid k-mers seen (before subsampling by hash)
    n_reads: int


def make_sketch(path, k=K, scale=SCALE, seed=SEED, chunk_reads=CHUNK_READS, max_reads=None):
    max_hash_threshold = np.uint64(min(2**64 - 1, 2**64 // scale))

    chunk_hashes, chunk_counts = [], []
    total_kmers = 0
    total_reads = 0
    for base_codes, num_chunk_reads in iter_code_chunks(path, chunk_reads, max_reads):
        total_reads += num_chunk_reads
        hashes = canonical_kmer_hashes(base_codes, k, seed)
        total_kmers += hashes.size
        kept_hashes = hashes[hashes < max_hash_threshold]
        if kept_hashes.size:
            unique_hashes, counts = np.unique(kept_hashes, return_counts=True)
            chunk_hashes.append(unique_hashes)
            chunk_counts.append(counts)

    if not chunk_hashes:
        return Sketch(np.empty(0, np.uint64), np.empty(0, np.int64), total_kmers, total_reads)

    all_hashes = np.concatenate(chunk_hashes)
    all_counts = np.concatenate(chunk_counts)
    merged_hashes, inverse_indices = np.unique(all_hashes, return_inverse=True)
    merged_counts = np.bincount(inverse_indices, weights=all_counts).astype(np.int64)
    return Sketch(merged_hashes, merged_counts, total_kmers, total_reads)


# ----------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------
def score_dataset(test_sketch, train_sketches, train_labels, classes):
    """Score of every class for one test dataset (higher = more likely).

    For every hash h of the test sketch and every class c let
        frac[c, h] = fraction of the training sketches of class c that contain h.
    A hash is more informative the fewer classes it occurs in:
        w[h] = log(#classes / #classes with frac > 0)      (0 if it occurs in every class)
    score[c] = sum_h w[h] * frac[c, h],
    finally divided by sum_c score[c]. Row normalization matters: AUC is computed per
    class *across test datasets*, and a dataset that resembles all classes (e.g. lots of
    human or ubiquitous DNA) would otherwise score high in every column.
    Hashes absent from all training sketches carry no information and are ignored.
    """
    num_classes = len(classes)
    uniform_scores = [1.0 / num_classes] * num_classes
    query_hashes = test_sketch.hashes
    if query_hashes.size == 0 or not train_sketches:
        return uniform_scores

    train_labels_arr = np.asarray(train_labels)
    hash_matches = np.array([
        np.isin(query_hashes, train_sketch.hashes, assume_unique=True)
        for train_sketch in train_sketches
    ])

    class_presence_frac = np.zeros((num_classes, query_hashes.size), dtype=float)
    for class_idx, cls in enumerate(classes):
        in_class = train_labels_arr == cls
        if in_class.any():
            class_presence_frac[class_idx] = hash_matches[in_class].mean(axis=0)

    num_classes_with_hash = (class_presence_frac > 0).sum(axis=0)
    seen_in_training = num_classes_with_hash > 0
    if not seen_in_training.any():
        return uniform_scores

    idf_weights = np.log(num_classes / num_classes_with_hash[seen_in_training])
    class_scores = (class_presence_frac[:, seen_in_training] * idf_weights).sum(axis=1)
    total_score = class_scores.sum()
    normalized_scores = class_scores / total_score if total_score > 0 else uniform_scores
    return [float(score) for score in normalized_scores]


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
    start_time = time.time()

    train_rows = read_tsv(train_tsv)
    train_files = [resolve_path(row[0], train_tsv) for row in train_rows]
    train_classes = [row[1] for row in train_rows]
    classes = sorted(set(train_classes))
    test_names = [row[0] for row in read_tsv(test_tsv)]
    test_files = [resolve_path(name, test_tsv) for name in test_names]

    train_sketches = []
    for train_file in train_files:
        sketch = make_sketch(train_file)
        train_sketches.append(sketch)
        log(f"[train] {train_file}: {sketch.hashes.size} hashes ({time.time() - start_time:.1f}s)")

    with open(out_tsv, "w") as out_file:
        out_file.write("\t".join(["fasta_file"] + classes) + "\n")
        for test_name, test_file in zip(test_names, test_files):
            test_sketch = make_sketch(test_file)
            scores = score_dataset(test_sketch, train_sketches, train_classes, classes)
            out_file.write("\t".join([test_name] + [f"{score:.8f}" for score in scores]) + "\n")
            log(f"[test] {test_file}: {test_sketch.hashes.size} hashes ({time.time() - start_time:.1f}s)")

    peak_mb = peak_mem_mb()
    elapsed = time.time() - start_time
    log(f"done in {elapsed:.1f}s" + (f", peak memory {peak_mb:.0f} MB" if peak_mb else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
