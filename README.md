# Assignment 2: Metagenomics Sample Classification (ADG 2026/27)

City-of-origin classifier for urban metagenomic samples (MetaSUB) based on *k*-mer sketches.

```bash
python3 classifier.py training_data.tsv testing_data.tsv output.tsv
```

Authors: **[to be filled in]**

## How It Works

1. **Dataset sketching.** For each `.fasta.gz` file, we extract canonical *k*-mers (`K = 21`; a *k*-mer and its reverse complement are treated as identical), hash their 8-byte little-endian 2-bit encodings using standard 64-bit MurmurHash3 (`mmh3.hash64`), and keep only hashes below $2^{64} / 500$ (**FracMinHash**, `SCALE = 500`) along with their occurrence counts.
   *k*-mers are built in vectorized NumPy using a binary-doubling scheme ($O(\log k)$ passes over the array instead of $k$).
2. **Per-class scoring for a test sample** (`score_dataset`):
   - For each hash `h` in the test sketch and each class `c`, compute `frac[c, h]` = the fraction of training sketches in class `c` that contain `h`.
   - Assign an IDF-like specificity weight `w[h] = log(#classes / #classes containing h)` (0 for hashes present in every class; hashes unseen in training are ignored).
   - Compute `score[c] = Σ_h w[h] · frac[c, h] / Σ_h w[h]`.
   - Normalize each test sample's scores by dividing by their sum across classes (**row normalization**).
     Because AUC-ROC is computed per class *across all test samples*, a sample that resembles every class (e.g., high human or ubiquitous microbial DNA content) would otherwise get inflated scores in every column; row normalization removes this bias.
3. **Compliance with assignment constraints:** Standard Python, NumPy, and `mmh3` only — no external *k*-mer/minimizer/sketching libraries, no multiprocessing, no JIT compilers, and no code in other languages.

## Results (Full `train1` / `test1` Data: 20 Training, 50 Testing Datasets)

Final classifier: **mean AUC-ROC = 0.9015** (`evaluate.py`).
Per-class AUC-ROC: Auckland 0.996, Berlin 0.983, Edinburgh 0.957, Kyiv 0.955, Tokyo 0.898, Singapore 0.867, **London 0.656**.

Parameter selection (`run_eval.py`; `LOO` = leave-one-out on the training set with the held-out sample truncated to 100k reads; `TEST` = training → test):

| Change | LOO | TEST |
|---|---|---|
| `k = 16`, mean containment per class, no normalization | 0.69 | 0.70 |
| Same, with row normalization | 0.73 | 0.81 |
| `k = 14 / 16 / 21 / 25 / 31` (`idf_norm`, `scale = 200`) | 0.44 / 0.70 / 0.82 / 0.82 / 0.82 | 0.80 / 0.83 / 0.91 / 0.91 / 0.91 |
| `k = 21`, `scale = 200 / 500` (`idf_norm`) | 0.82 / 0.82 | 0.91 / 0.90 |

Takeaways:
- Row normalization adds roughly `+0.11` AUC on `TEST`.
- `k >= 21` clearly outperforms `k <= 16`, and performance plateaus above 21.
- `scale = 200` and `scale = 500` perform equivalently (the smaller sketch is sufficient).
- Variants using class-union (`idf_any_norm`), nearest-neighbor (`idf_nn_norm`), or filtering out singleton *k*-mers did not yield a clear improvement.
- Differences of `0.01–0.03` are within noise (50 test samples, 20 in LOO). Since `TEST` was also inspected during parameter selection, slightly lower AUC should be expected on hidden evaluation data.

Error analysis: Top-1 accuracy is only `0.64`. Half of the London test samples score highest for Edinburgh, and several Kyiv samples score highest for Singapore (`analyze.py`). The root cause has not been investigated (there are only 2–3 training datasets per city).

## Downsampling Experiments (Additional Items 1 & 2)

`downsample.py`: reads in each dataset are randomly subsampled by assigning each read $u \sim U[0, 1)$ and keeping reads with $u < r$ for each ratio $r$ (yielding nested subsets computed in a single pass), repeated across 5 independent random seeds. Full `train1` / `test1` data, `K = 21`, `SCALE = 500`, using `classifier.score_dataset`. Mean AUC-ROC (mean ± s.d. across 5 seeds):

| Fraction of reads | A: Training downsampled (full test) | B: Test downsampled (full training) |
|---|---|---|
| 10% | 0.882 ± 0.005 | 0.898 ± 0.006 |
| 20% | 0.892 ± 0.004 | 0.900 ± 0.004 |
| 30% | 0.895 ± 0.004 | 0.901 ± 0.001 |
| 50% | 0.900 ± 0.005 | 0.902 ± 0.003 |
| 70% | 0.902 ± 0.003 | 0.902 ± 0.002 |
| 100% | 0.9015 | 0.9015 |

Plot: `downsample_full.png`; raw measurements: `downsample_full.csv`.

- **B (test downsampled):** Performance is nearly invariant to test depth — at 10% of reads (~10k reads), AUC drops by only `0.004`.
- **A (training downsampled):** The drop is larger but still mild — at 10% of training reads, AUC is `0.882` (`-0.019`), and from 50% upward it is essentially flat. The lowest single run across the entire experiment is `0.878`, well above the `0.75` threshold.
- **Hypothesis (unverified):** At `SCALE = 500`, even 10k test reads yield several thousand hashes, which suffices for scoring a query sample, whereas downsampling training references drops rarer city-specific *k*-mers.

## Runtime & Memory

Measured on the `students` server (Python 3.13.5, NumPy 2.2.4) on full `train1` / `test1` data (20 training datasets with ≥ 1 M reads each and 50 test datasets with ≥ 100 k reads each — at least 25 M reads total):

- **Total runtime:** `193 s` (`time`: real 3m13s), i.e., **~8 s per 1 M reads** (well below the 120 s/1 M reads target for full speed points).
- **Peak memory:** `168 MB` (limit: 1 GB; logged directly by `classifier.py` as `done in …s, peak memory …MB`).

For comparison, on a Windows laptop sketching alone takes ~20 s per 1 M reads.
On the extended evaluation dataset (40 training, 100 testing datasets), runtime and memory are expected to scale roughly linearly with total reads (estimated, not measured): a few minutes and slightly over 200 MB.

## Files

| File | Description |
|---|---|
| `classifier.py` | Main submission script |
| `run_eval.py` | Leave-one-out + test AUC grid search over `(k, scale, scoring method, count filter)` with on-disk sketch caching |
| `analyze.py` | Per-class AUC, confusion matrix, and list of misclassified samples |
| `downsample.py` | Additional items 1 & 2: nested random read downsampling for train/test across multiple seeds, CSV + mean ± s.d. plot |
| `test_kmers.py` | Correctness tests comparing vectorized *k*-mer extraction/hashing against a naive pure-Python reference |
| `test_downsample.py` | Correctness tests for nested read downsampling |
| `bench.py` | Synthetic 1 M-read speed and memory benchmark |
| `wyniki_runda2.txt`, `wyniki_runda3.txt` | Raw `run_eval.py` logs on the full dataset |
| `downsample_full.csv`, `downsample_full.png` | Raw results and plot from `downsample.py` |
| `AI_USAGE.md` | Scope of AI usage and prompt log |

## Usage

Run from the directory containing `train1/`, `test1/`, and the TSV files (paths in the TSV files are relative):

```bash
python3 classifier.py train1_data.tsv test1_data.tsv output.tsv
python3 evaluate.py output.tsv test1_ground_truth.tsv          # evaluate.py provided by the instructor
python3 test_kmers.py
python3 run_eval.py --train train1_data.tsv --test test1_data.tsv --truth test1_ground_truth.tsv --k 21 --scale 200 500
python3 analyze.py output.tsv test1_ground_truth.tsv
python3 downsample.py --train train1_data.tsv --test test1_data.tsv --truth test1_ground_truth.tsv --seeds 0 1 2 3 4 --out downsample_full
```

FASTA data files are not tracked in the repository (1.3 GB); on the `students` server they live in `/home/staff/iinf/ajank/adg`.
