"""Benchmark make_sketch on a synthetic 1 M-read gzipped FASTA (random 151-bp reads, ~3% with an N)."""
import gzip
import os
import sys
import tempfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..")]   # works with classifier.py next to this file or one level up
import classifier as C  # noqa: E402

N_READS = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
PATH = os.path.join(tempfile.gettempdir(), "adg_bench", f"synth_{N_READS}.fasta.gz")


def make_synth(path, n_reads, L=151, block=10_000, seed=0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(seed)
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    with gzip.open(path, "wb", compresslevel=1) as fh:
        done = 0
        while done < n_reads:
            n = min(block, n_reads - done)
            arr = bases[rng.integers(0, 4, size=(n, L), dtype=np.uint8)]
            # ~3% of reads get one N, like the real data
            rows = rng.random(n) < 0.03
            arr[rows, rng.integers(0, L, size=rows.sum())] = ord("N")
            seqs = arr.tobytes()
            out = []
            for i in range(n):
                out.append(b">r%d\n" % (done + i))
                out.append(seqs[i * L:(i + 1) * L] + b"\n")
            fh.write(b"".join(out))
            done += n


def rss_mb():
    """Peak memory of this process in MB (Linux/macOS: resource, Windows: psutil)."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024 ** 2) if sys.platform == "darwin" else rss / 1024
    except ImportError:                                                     # Windows
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024 ** 2         # bytes -> MB


if __name__ == "__main__":
    if not os.path.exists(PATH):
        t = time.time()
        make_synth(PATH, N_READS)
        print(f"generated {PATH} in {time.time() - t:.1f}s ({os.path.getsize(PATH) / 1e6:.0f} MB)")

    # 1) pure reading + decoding (no k-mers)
    t = time.time()
    tot = sum(nr for _, nr in C.iter_code_chunks(PATH))
    t_read = time.time() - t
    print(f"read+decode only : {t_read:6.1f}s for {tot} reads")

    # 2) full sketch for several (k, scale)
    for k, scale in [(21, 50), (21, 1000), (31, 50), (16, 50)]:
        t = time.time()
        sk = C.make_sketch(PATH, k=k, scale=scale)
        dt = time.time() - t
        print(f"sketch k={k:2d} scale={scale:5d}: {dt:6.1f}s -> {dt / (sk.n_reads / 1e6):5.1f} s per 1M reads, "
              f"{sk.hashes.size:8d} hashes ({sk.n_kmers} k-mers), peak RSS so far {rss_mb():.0f} MB")
