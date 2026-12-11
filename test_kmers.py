"""Correctness test: vectorised canonical k-mer hashing vs. a naive pure-Python reference."""
import os
import random
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.join(_HERE, "..")]   # works with classifier.py next to this file or one level up
import classifier as C  # noqa: E402

M64 = (1 << 64) - 1
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def fmix64(x, seed):
    x ^= seed
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & M64
    x ^= x >> 33
    x = (x * 0xC4CEB9FE1A85EC53) & M64
    x ^= x >> 33
    return x


def to_int(s):
    v = 0
    for ch in s:
        v = (v << 2) | CODE[ch]
    return v


def reference(reads, k, seed):
    """Multiset of hashes of canonical k-mers, k-mers with non-ACGT skipped."""
    out = []
    for r in reads:
        r = r.upper()
        for i in range(len(r) - k + 1):
            w = r[i:i + k]
            if any(ch not in CODE for ch in w):
                continue
            rc = "".join(COMP[ch] for ch in reversed(w))
            out.append(fmix64(min(to_int(w), to_int(rc)), seed))
    return sorted(out)


def run(k, n_reads=60, seed=C.SEED):
    rng = random.Random(1000 + k)
    reads = []
    for _ in range(n_reads):
        L = rng.randint(max(5, k - 3), 160)      # includes reads shorter than k
        s = [rng.choice("ACGT") for _ in range(L)]
        for _ in range(rng.randint(0, 3)):        # sprinkle N and lowercase
            s[rng.randrange(L)] = "N"
        r = "".join(s)
        if rng.random() < 0.2:
            r = r.lower()
        reads.append(r)
    buf = ("\n".join(reads) + "\n").encode()
    codes = C._LUT[np.frombuffer(buf, dtype=np.uint8)]
    got = sorted(int(x) for x in C.canonical_kmer_hashes(codes, k, seed))
    want = reference(reads, k, seed)
    assert got == want, f"k={k}: mismatch ({len(got)} vs {len(want)} k-mers)"
    return len(got)


if __name__ == "__main__":
    for k in [1, 2, 3, 5, 8, 11, 16, 21, 24, 25, 31, 32]:
        n = run(k)
        print(f"k={k:2d}: OK ({n} k-mers identical to the naive reference)")
    # reverse-complement invariance: a read and its reverse complement give the same sketch
    rng = random.Random(7)
    r = "".join(rng.choice("ACGT") for _ in range(300))
    rc = "".join(COMP[c] for c in reversed(r))
    f = lambda s: np.sort(C.canonical_kmer_hashes(C._LUT[np.frombuffer((s + "\n").encode(), np.uint8)], 21))
    assert np.array_equal(f(r), f(rc))
    print("reverse-complement invariance: OK")
