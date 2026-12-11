# Assignment 2: klasyfikacja próbek metagenomicznych (ADG 2026/27)

Klasyfikator miasta pochodzenia próbki metagenomicznej (MetaSUB) oparty na sketchach k-merów.

```
python3 classifier.py training_data.tsv testing_data.tsv output.tsv
```

Autorzy: **[uzupełnić]**

## Jak to działa

1. **Sketch zbioru.** Dla każdego pliku `.fasta.gz` liczymy k-mery kanoniczne (k = 21; k-mer i jego odwrotna
   komplementarna traktowane jako jeden), haszujemy je (murmur3 fmix64, napisany w NumPy) i zachowujemy tylko te,
   których hasz jest mniejszy od 2^64 / 500 (**FracMinHash**, `SCALE = 500`), razem z liczbą wystąpień.
   K-mery wyciągane są wektorowo w NumPy metodą „podwajania” (O(log k) przebiegów po tablicy zamiast k).
2. **Wynik klasy dla próbki testowej** (`score_dataset`):
   - dla każdego hasza `h` sketchu testowego i klasy `c` liczymy `frac[c, h]` = jaka część sketchy treningowych klasy `c` zawiera `h`,
   - waga swoistości `w[h] = log(#klas / #klas, w których występuje h)` (podobnie jak IDF; 0 dla haszy obecnych we wszystkich klasach),
   - `score[c] = Σ_h w[h]·frac[c, h] / Σ_h w[h]`,
   - na końcu wyniki próbki dzielimy przez ich sumę po klasach (**normalizacja wiersza**).
   AUC liczone jest dla każdej klasy *po wszystkich próbkach*, więc próbka podobna do wszystkich klas
   (np. dużo ludzkiego DNA) zawyżałaby swoją linię; normalizacja to usuwa.
3. Zgodnie z zadaniem: tylko standardowy Python i NumPy; żadnych bibliotek do k-merów/minimizerów/sketchy,
   multiprocessingu, JIT ani kodu w innych językach.

## Wyniki (pełne dane `train1` / `test1`, 20 zbiorów treningowych, 50 testowych)

Końcowy program: **średnie AUC-ROC = 0,9015** (`evaluate.py`). Po klasach: Auckland 0,996, Berlin 0,983,
Edinburgh 0,957, Kyiv 0,955, Tokyo 0,898, Singapore 0,867, **London 0,656**.

Wybór parametrów (`run_eval.py`; LOO = leave-one-out na treningu, próbka obcięta do 100 k odczytów; TEST = trening → test):

| zmiana | LOO | TEST |
|---|---|---|
| k = 16, containment (średnia po klasie), bez normalizacji | 0,69 | 0,70 |
| to samo z normalizacją wiersza | 0,73 | 0,81 |
| k = 14 / 16 / 21 / 25 / 31 (`idf_norm`, scale 200) | 0,44 / 0,70 / 0,82 / 0,82 / 0,82 | 0,80 / 0,83 / 0,91 / 0,91 / 0,91 |
| k = 21, scale 200 / 500 (`idf_norm`) | 0,82 / 0,82 | 0,91 / 0,90 |

Wnioski: normalizacja wiersza daje ok. +0,11 na teście; k ≥ 21 jest wyraźnie lepsze od k ≤ 16, a powyżej 21 wynik się
nie zmienia; scale 200 i 500 dają to samo (mały sketch wystarcza). Warianty „suma referencji klasy”, „najbliższy sąsiad”
i filtr k-merów występujących raz nie dały wyraźnej poprawy. Różnice rzędu 0,01–0,03 mieszczą się w szumie
(50 próbek testowych, 20 w LOO). Parametry wybierano także po TEST, więc na ukrytych danych można się spodziewać
wyniku nieco niższego.

Błędy: trafność top-1 to tylko 0,64. Połowa próbek z Londynu ma najwyższy wynik dla Edynburga, a część próbek z Kijowa dla
Singapuru (`analyze.py`). Przyczyny nie zbadano (w treningu jest tylko 2–3 zbiory na miasto).

## Próbkowanie w dół (dodatkowe elementy 1 i 2)

`downsample.py`: odczyty każdego zbioru są losowane (każdy odczyt dostaje liczbę losową `u`, a proporcja `r` oznacza
odczyty z `u < r`; podzbiory są więc zagnieżdżone), a całość powtórzono dla 5 niezależnych losowań. Pełne dane `train1` / `test1`,
`K = 21`, `SCALE = 500`, scoring jak w programie. Średnie AUC-ROC (średnia ± odch. std. z 5 powtórzeń):

| ułamek odczytów | A: trening próbkowany w dół (test w całości) | B: test próbkowany w dół (trening w całości) |
|---|---|---|
| 10% | 0,882 ± 0,005 | 0,898 ± 0,006 |
| 20% | 0,892 ± 0,004 | 0,900 ± 0,004 |
| 30% | 0,895 ± 0,004 | 0,901 ± 0,001 |
| 50% | 0,900 ± 0,005 | 0,902 ± 0,003 |
| 70% | 0,902 ± 0,003 | 0,902 ± 0,002 |
| 100% | 0,9015 | 0,9015 |

Wykres: `downsample_full.png`, wszystkie pomiary: `downsample_full.csv`.

- **B (test):** wynik prawie nie zależy od liczby odczytów testowych: przy 10% odczytów (ok. 10 k) AUC spada tylko o 0,004.
- **A (trening):** spadek jest wyraźniejszy, ale łagodny: przy 10% odczytów treningowych AUC to 0,882 (−0,019), od 50% w górę
  praktycznie bez różnicy. Najniższy pojedynczy pomiar w całym eksperymencie to 0,878, czyli daleko powyżej progu 0,75.
- Hipoteza (niesprawdzona): przy `SCALE = 500` nawet 10 k odczytów daje kilka tysięcy haszy, co wystarcza do oceny próbki,
  a w referencjach przy mniejszej liczbie odczytów giną rzadsze k-mery klas.

## Czas i pamięć

Pomiar na serwerze studenckim (Python 3.13.5, NumPy 2.2.4), pełne dane `train1` / `test1`
(20 zbiorów treningowych po ≥ 1 M odczytów i 50 testowych po ≥ 100 k, razem co najmniej 25 M odczytów):

- **czas całego programu: 193 s** (`time`: real 3m13s), czyli ok. **8 s na 1 M odczytów** przy limicie 120 s,
- **szczytowa pamięć: 168 MB** (limit 1 GB; program sam to loguje: `done in …s, peak memory …MB`).

Dla porównania, na laptopie z Windowsem samo sketchowanie to ok. 20 s na 1 M odczytów.
Dla danych rozszerzonych (40 zbiorów treningowych, 100 testowych) czas i pamięć będą większe mniej więcej proporcjonalnie
do liczby odczytów (szacunek, nie pomiar): kilka minut i niewiele ponad 200 MB.

## Pliki

| plik | do czego |
|---|---|
| `classifier.py` | właściwy program (to jest oddawane) |
| `run_eval.py` | leave-one-out + AUC na teście dla siatki (k, scale, metoda scoringu); sketche są cache'owane |
| `analyze.py` | AUC na klasę, macierz pomyłek, lista źle sklasyfikowanych próbek |
| `downsample.py` | dodatkowe elementy: trening / test próbkowany w dół (zagnieżdżone losowe podzbiory odczytów, kilka powtórzeń, wykres średnia ± odch. std.) |
| `test_kmers.py` | k-mery i hasze kontra naiwna implementacja w czystym Pythonie |
| `test_downsample.py` | poprawność próbkowania odczytów |
| `bench.py` | czas i pamięć na syntetycznych danych |
| `wyniki_runda2.txt`, `wyniki_runda3.txt` | surowe wyniki `run_eval.py` na pełnych danych |
| `downsample_full.csv`, `downsample_full.png` | wyniki i wykres próbkowania w dół (`downsample.py`) |
| `AI_USAGE.md` | zakres użycia AI i lista promptów |

## Uruchamianie

Z katalogu, w którym leżą `train1/`, `test1/` i pliki TSV (ścieżki w TSV są względne):

```
python3 classifier.py train1_data.tsv test1_data.tsv output.tsv
python3 evaluate.py output.tsv test1_ground_truth.tsv          # evaluate.py dostarczył prowadzący
python3 test_kmers.py
python3 run_eval.py --train train1_data.tsv --test test1_data.tsv --truth test1_ground_truth.tsv --k 21 --scale 200 500
python3 analyze.py output.tsv test1_ground_truth.tsv
python3 downsample.py --train train1_data.tsv --test test1_data.tsv --truth test1_ground_truth.tsv --seeds 0 1 2 3 4 --out downsample_full
```

Dane FASTA nie są w repozytorium (1,3 GB); na serwerze studenckim leżą w `/home/staff/iinf/ajank/adg`.
