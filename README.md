# Assignment 2: Metagenomics Sample Classification (ADG 2026/27)

City-of-origin classifier for urban metagenomic samples (MetaSUB, 7 cities: Auckland, Berlin, Edinburgh, Kyiv, London, Singapore, Tokyo) based on FracMinHash *k*-mer sketches.

```bash
python3 classifier.py training_data.tsv testing_data.tsv output.tsv
```

Authors: **[to be filled in]**

## How It Works

All of this is in `classifier.py`, built on NumPy and `mmh3` only.

1. **Reading.** Each `.fasta.gz` is streamed in chunks of `CHUNK_READS = 5000` reads. Bases map to 2-bit codes (A=0, C=1, G=2, T=3, case-insensitive). Any other byte (`N`, the newline between reads) becomes an "invalid" code, so no *k*-mer can contain an `N` or span two reads.
2. **Canonical *k*-mers** (`canonical_kmer_hashes`, `K = 21`). The forward and reverse-complement *k*-mers of every window are built as base-4 numbers in `uint64` arrays, one base position at a time (`for pos in range(k)`), all vectorised. The canonical *k*-mer is `min(forward, revcomp)`.
3. **Hashing.** Each canonical *k*-mer is hashed as 8 little-endian bytes with `mmh3.hash64(..., seed=42, signed=False)[0]`.
4. **Sketch** (`make_sketch`). FracMinHash keeps hashes `< 2^64 / SCALE` (`SCALE = 500`, so about 1/500 of all *k*-mers), together with how often each occurs. The result is a `Sketch(hashes, counts, n_kmers, n_reads)`.
5. **Scoring a test sample** (`score_dataset`):
   - `frac[c, h]`: the fraction of class-`c` training sketches that contain test hash `h`.
   - `w[h] = log(#classes / #classes containing h)`: an IDF-style specificity weight, 0 for hashes found in every class. Hashes not found in any training sketch are ignored.
   - `score[c] = Σ_h w[h] · frac[c, h]`, then divided by the sum over classes (**row normalization**). AUC-ROC is computed per class *across* test samples, so without this step a sample that looks like every class (lots of human or ubiquitous DNA) would score high in every column.
   - If there is nothing to score (empty sketch, no shared hashes), every class gets `1 / #classes`.
6. **Output.** A TSV with a header `fasta_file <class_1> … <class_n>` (classes sorted alphabetically) and one row per test dataset. Progress goes to stderr, ending with `done in …s, peak memory … MB`.

FASTA paths in the input TSVs are resolved relative to the current directory first, then relative to the TSV file's own directory.

**Assignment constraints:** standard Python + NumPy + `mmh3`. No external *k*-mer, minimizer or sketching libraries, no multiprocessing, no JIT, no code in other languages.

## Results (full `train1` / `test1`: 20 training, 50 test datasets)

Final classifier: **mean AUC-ROC = 0.9015** (`evaluate.py`).
Per-class AUC-ROC: Auckland 0.996, Berlin 0.983, Edinburgh 0.957, Kyiv 0.955, Tokyo 0.898, Singapore 0.867, **London 0.656**.

Parameter selection. `LOO` is leave-one-out on the training set, with the held-out sample cut to its first 100k reads. `TEST` is training → test. These runs used an earlier, larger version of `run_eval.py` that could also compare scoring methods and count filters; its raw logs are in `wyniki_runda2.txt` and `wyniki_runda3.txt`. The current `run_eval.py` only searches over `k` and `scale` with the final scoring (`idf_norm` = `classifier.score_dataset`).

| Change | LOO | TEST |
|---|---|---|
| `k = 16`, mean containment per class, no normalization | 0.69 | 0.70 |
| Same, with row normalization | 0.73 | 0.81 |
| `k = 14 / 16 / 21 / 25 / 31` (`idf_norm`, `scale = 200`) | 0.44 / 0.70 / 0.82 / 0.82 / 0.82 | 0.80 / 0.83 / 0.91 / 0.91 / 0.91 |
| `k = 21`, `scale = 200 / 500` (`idf_norm`) | 0.82 / 0.82 | 0.91 / 0.90 |

Takeaways:
- Row normalization adds about `+0.11` AUC on `TEST`.
- `k >= 21` is clearly better than `k <= 16`, and there is no gain above 21.
- `scale = 200` and `scale = 500` perform the same, so the smaller sketch is enough.
- The other variants gave no clear improvement: class union (`idf_any_norm`), nearest neighbour (`idf_nn_norm`), and dropping low-count hashes (`--filters`).
- Differences of `0.01–0.03` are within noise (50 test samples, 20 in LOO). `TEST` was looked at during parameter selection, so expect slightly lower AUC on hidden data.

Error analysis (`analyze.py`): top-1 accuracy is only `0.64`. Half of the London test samples score highest for Edinburgh, and several Kyiv samples score highest for Singapore. We have not found out why; there are only 2–3 training datasets per city.

## Downsampling Experiments (Additional Items 1 & 2)

`downsample.py` runs two experiments for each read ratio `r` (default `0.1 0.2 0.3 0.5 0.7 1.0`) and seed (default `0–4`):

- **A:** training datasets downsampled to `r`, full test datasets.
- **B:** full training datasets, test datasets downsampled to `r`.

To downsample, each read is kept independently with probability `r` (`random.Random(seed)`) and written to a temporary `.fasta.gz`. That file is sketched with `classifier.make_sketch` and scored with `classifier.score_dataset`. Each ratio is sampled on its own, so the subsets for different ratios are not nested. At `r = 1.0` the full-data AUC is reused. The script writes `<out>.csv` (one row per experiment/ratio/seed), `<out>.png` (mean ± s.d. per ratio, with the 0.75 threshold marked) and a summary table on stdout.

Results on full `train1` / `test1` (`K = 21`, `SCALE = 500`, 5 seeds), mean AUC-ROC ± s.d.:

| Fraction of reads | A: training downsampled | B: test downsampled |
|---|---|---|
| 10% | 0.882 ± 0.005 | 0.898 ± 0.006 |
| 20% | 0.892 ± 0.004 | 0.900 ± 0.004 |
| 30% | 0.895 ± 0.004 | 0.901 ± 0.001 |
| 50% | 0.900 ± 0.005 | 0.902 ± 0.003 |
| 70% | 0.902 ± 0.003 | 0.902 ± 0.002 |
| 100% | 0.9015 | 0.9015 |

Plot: `downsample_full.png`; raw data: `downsample_full.csv`. These numbers come from an earlier version of `downsample.py` that drew nested subsets in a single pass. Read selection was also Bernoulli(`r`) per read.

- **B (test downsampled):** almost no effect. With 10% of reads (~10k), AUC drops by only `0.004`.
- **A (training downsampled):** a larger but still mild drop: `0.882` at 10% (`-0.019`), flat from 50% upward. The worst single run is `0.878`, well above `0.75`.
- **Hypothesis (unverified):** at `SCALE = 500`, 10k test reads still give several thousand hashes, which is enough to score a query. Downsampling the training references instead loses rarer city-specific *k*-mers.

`downsample.csv` / `downsample.png` come from a run of the current script on a different, much smaller dataset (full-data AUC 0.64), not `train1` / `test1`.

## Runtime & Memory

Measured on the `students` server on full `train1` / `test1` (20 training datasets of ≥ 1 M reads and 50 test datasets of ≥ 100 k reads, at least 25 M reads in total):

- **Total runtime:** `784.9 s` (~13 min), i.e. **~31 s per 1 M reads**, well under the 120 s / 1 M reads target.
- **Peak memory:** `169 MB` (limit 1 GB), as logged by `classifier.py`.

On the extended dataset (40 training, 100 test datasets), runtime and memory should scale roughly linearly with total reads: about 26 min and a little over 200 MB (an estimate, not measured).

`bench.py [N_READS]` builds a synthetic gzipped FASTA (default 1 M random 151-bp reads, ~3% containing an `N`). It times reading alone and `make_sketch` for several `(k, scale)` pairs.

## Files

| File | Description |
|---|---|
| `classifier.py` | Submission script: reading, *k*-mer hashing, FracMinHash sketching, scoring |
| `run_eval.py` | Grid search over the classifier's `K` and `SCALE`: leave-one-out and test AUC of `classifier.score_dataset`. Optional on-disk sketch cache (`--cache DIR`) and parallel sketching in worker processes (`--jobs N`; dev tool only, `classifier.py` stays single-process). |
| `analyze.py` | Per-class AUC, top-1 accuracy, confusion matrix, list of misclassified samples with station and rank of the true class |
| `downsample.py` | Additional items 1 & 2: train/test read downsampling over several ratios and seeds, CSV + plot |
| `test_kmers.py` | Checks vectorised canonical *k*-mer hashing against a naive pure-Python version (k = 1…32), and that a read and its reverse complement give the same hashes |
| `test_downsample.py` | Tests for `downsample.py`: kept reads are intact and in their original order, their number fits Binomial(n, r), the same seed gives the same reads, and the downsampled sketch matches a sketch of the downsampled file. Uses a synthetic FASTA, or a `.fasta.gz` given as an argument. |
| `bench.py` | Synthetic speed / memory benchmark |
| `assignment_metagenomics/` | Assignment TSVs (`train0/1`, `test0/1`, ground truth) and the instructor's `evaluate.py` |
| `wyniki_runda2.txt`, `wyniki_runda3.txt` | Raw logs of the earlier `run_eval.py` on the full dataset |
| `downsample_full.csv/.png`, `downsample.csv/.png` | Downsampling results (see above) |
| `slides.html/.pdf/.pptx` | Presentation |
| `AI_USAGE.md` | How AI was used, and the prompt log |
| `TODO.md` | Team task list (in Polish) |

## Usage

`classifier.py` needs only `numpy` and `mmh3`. The helper scripts also use `scikit-learn`, `pandas` (for `evaluate.py`) and `matplotlib` (optional, for plots). All of them are in `pyproject.toml`, so `uv sync` installs everything.

Put the data folders (`train1/`, `test1/`, …) either in the current directory or next to the TSV files:

```bash
python3 classifier.py assignment_metagenomics/train1_data.tsv assignment_metagenomics/test1_data.tsv output.tsv
```

```bash
python3 assignment_metagenomics/evaluate.py output.tsv assignment_metagenomics/test1_ground_truth.tsv
```

```bash
python3 analyze.py output.tsv assignment_metagenomics/test1_ground_truth.tsv
```

```bash
python3 test_kmers.py && python3 test_downsample.py
```

```bash
python3 run_eval.py --train assignment_metagenomics/train1_data.tsv --test assignment_metagenomics/test1_data.tsv --truth assignment_metagenomics/test1_ground_truth.tsv --k 21 --scale 200 500 --cache adg_cache --jobs 4
```

```bash
python3 downsample.py --train assignment_metagenomics/train1_data.tsv --test assignment_metagenomics/test1_data.tsv --truth assignment_metagenomics/test1_ground_truth.tsv --seeds 0 1 2 3 4 --out downsample_full
```

The FASTA data is not in the repository (1.3 GB). On the `students` server it is in `/home/staff/iinf/ajank/adg`.
