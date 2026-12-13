"""Checks that the random read downsampling of downsample.py does what it claims.

    python3 test_downsample.py [reads.fasta.gz]

Without an argument a small synthetic gzipped FASTA is generated.
"""
import gzip
import os
import random
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import classifier as C  # noqa: E402
import downsample as D  # noqa: E402

K, SCALE, SEED = 16, 3, 7
RATIOS = [0.1, 0.3, 0.5]


def make_synth(path, n_reads=2000, length=120, seed=0):
    rng = random.Random(seed)
    with gzip.open(path, "wb") as fh:
        for i in range(n_reads):
            seq = "".join(rng.choice("ACGTN" if rng.random() < 0.05 else "ACGT") for _ in range(length))
            fh.write(f">r{i}\n{seq}\n".encode())


def records(path):
    """List of (header, sequence) line pairs."""
    with gzip.open(path, "rb") as fh:
        lines = fh.readlines()
    return [(lines[i], lines[i + 1]) for i in range(0, len(lines), 2)]


def downsampled_records(src, ratio, seed, tmp_dir):
    dst = os.path.join(tmp_dir, f"sub_{ratio}_{seed}.fasta.gz")
    D.downsample_fasta(src, dst, ratio, random.Random(seed))
    return dst, records(dst)


def same_sketch(a, b):
    return (np.array_equal(a.hashes, b.hashes) and np.array_equal(a.counts, b.counts)
            and a.n_reads == b.n_reads and a.n_kmers == b.n_kmers)


def main():
    with tempfile.TemporaryDirectory() as tmp_dir:
        if len(sys.argv) > 1:
            path = sys.argv[1]
        else:
            path = os.path.join(tmp_dir, "synth.fasta.gz")
            make_synth(path)
        original = records(path)
        n = len(original)

        # 1) ratio 1.0 keeps every read; ratio 0.0 keeps none
        _, kept_all = downsampled_records(path, 1.0, SEED, tmp_dir)
        assert kept_all == original
        _, kept_none = downsampled_records(path, 0.0, SEED, tmp_dir)
        assert kept_none == []
        print("ratio 1.0 keeps all reads, ratio 0.0 keeps none: OK")

        for ratio in RATIOS:
            dst, kept = downsampled_records(path, ratio, SEED, tmp_dir)

            # 2) kept reads are intact records of the original, in the original order
            it = iter(original)
            assert all(rec in it for rec in kept), ratio

            # 3) the number of kept reads is consistent with Binomial(n, ratio)
            mean, sd = n * ratio, (n * ratio * (1 - ratio)) ** 0.5
            assert abs(len(kept) - mean) < 5 * sd, (ratio, len(kept), mean)

            # 4) same seed -> same reads; another seed -> other reads
            _, again = downsampled_records(path, ratio, SEED, tmp_dir)
            _, other = downsampled_records(path, ratio, SEED + 1, tmp_dir)
            assert again == kept and other != kept, ratio

            # 5) sketch_downsampled == make_sketch of the downsampled file (same seed)
            sk = D.sketch_downsampled(path, ratio, random.Random(SEED), K, SCALE)
            assert same_sketch(sk, C.make_sketch(dst, k=K, scale=SCALE)), ratio
            assert sk.n_reads == len(kept)
            print(f"ratio {ratio}: {len(kept)} of {n} reads, intact, reproducible, sketch matches: OK")

        # 6) sketch_downsampled at ratio 1.0 == the ordinary sketch of the whole file
        full = D.sketch_downsampled(path, 1.0, random.Random(SEED), K, SCALE)
        assert same_sketch(full, C.make_sketch(path, k=K, scale=SCALE))
        print("ratio 1.0 sketch == normal sketch of the whole file: OK")


if __name__ == "__main__":
    main()
