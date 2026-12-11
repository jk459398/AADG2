"""Checks that the nested random read sampling of downsample.py is exactly what it claims to be."""
import gzip
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import classifier as C  # noqa: E402
import downsample as D  # noqa: E402

PATH = sys.argv[1] if len(sys.argv) > 1 else "train0/SRR27257649_1.fasta.gz"
K, SCALE, SEED = 16, 3, 7
RATIOS = [0.1, 0.3, 0.5, 1.0]
CHUNK = 64      # small, so that the sampling crosses many chunk boundaries

sk = D.multi_ratio_sketches(PATH, RATIOS, SEED, K, SCALE, chunk_reads=CHUNK)

# 1) ratio 1.0 == the ordinary sketch of the whole file
ref = C.make_sketch(PATH, k=K, scale=SCALE)
assert np.array_equal(sk[-1].hashes, ref.hashes) and np.array_equal(sk[-1].counts, ref.counts)
assert sk[-1].n_reads == ref.n_reads
print("ratio 1.0 == normal sketch of the whole file: OK")

# 2) every ratio r == ordinary sketch of the FASTA file that contains exactly the reads with u < r
name = D.short_name(PATH)
for ri, r in enumerate(RATIOS[:-1]):
    kept, ci = [], 0
    with gzip.open(PATH, "rb") as fh:
        lines = fh.readlines()
    recs = [(lines[i], lines[i + 1]) for i in range(0, len(lines), 2)]
    for start in range(0, len(recs), CHUNK):
        chunk = recs[start:start + CHUNK]
        u = D.read_uniforms(SEED, name, start // CHUNK, len(chunk))
        kept += [rec for rec, ui in zip(chunk, u) if ui < r]
    with tempfile.TemporaryDirectory() as d:
        tmp = os.path.join(d, "sub.fasta.gz")
        with gzip.open(tmp, "wb") as out:
            out.write(b"".join(h + s for h, s in kept))
        exp = C.make_sketch(tmp, k=K, scale=SCALE)
    assert exp.n_reads == len(kept) == sk[ri].n_reads
    assert np.array_equal(exp.hashes, sk[ri].hashes) and np.array_equal(exp.counts, sk[ri].counts), r
    print(f"ratio {r}: identical to a sketch of the explicitly selected {len(kept)} of {len(recs)} reads: OK")

# 3) nested
for a, b in zip(sk[:-1], sk[1:]):
    pos = np.searchsorted(b.hashes, a.hashes)
    assert (b.hashes[pos] == a.hashes).all() and (b.counts[pos] >= a.counts).all()
print("nested (smaller sample is contained in the larger one, counts monotone): OK")
