# TODO: Assignment 2, klasyfikacja próbek metagenomicznych (ADG, 2026/27)

**Cel:** `python3 classifier.py training_data.tsv testing_data.tsv output.tsv`. Program liczy sketche zbiorów treningowych i testowych (próbki MetaSUB z metra) i zwraca dla każdej próbki testowej wyniki dla 7 miast: Auckland, Berlin, Edinburgh, Kyiv, London, Singapore, Tokyo. Ocena to średnie AUC-ROC po klasach.

**Twarde terminy:** kod na Moodle **13.12**, slajdy **14.12**, prezentacja na zajęciach **15.12**.
**Proponowane terminy wewnętrzne:** baseline działa do 6.12, strojenie do 9.12, dodatkowe elementy do 11.12, zamrożenie kodu 12.12.

## Ograniczenia (nie łamać)
- Dozwolone: standardowy Python, NumPy, SciPy, Pandas, scikit-learn, Biopython, mmh3.
- Zakazane: gotowe biblioteki do profili k-merów, minimizerów i sketchy (własna implementacja), multiprocessing, JIT, kod w innych językach.
- Limity: 5 h, 1 GB RAM. Bez spakowanego virtualenv w rozwiązaniu.
- Czas: ≤ 2 min na 1 M odczytów daje 2 pkt, ≤ 5 min daje 1 pkt.

## 0. Organizacja
- [ ] Zgłosić zespół mailem do aleksander.jankowski@uw.edu.pl (termin minął 24.11, więc sprawdzić, czy zostało zgłoszone)
- [ ] Ustalić podział pracy (patrz tabela poniżej)
- [ ] Ustalić z prowadzącym, czy do limitu czasu liczy się też trening
- [ ] Ustalić, ile dodatkowych elementów robimy (2 osoby: 1, 3 osoby: 2)

| Zadanie | Kto | Termin |
|---|---|---|
| Sketching (rdzeń) | | |
| Scoring / klasyfikacja | | |
| Walidacja i eksperymenty | | |
| Dodatkowe elementy | | |
| Slajdy i prezentacja | | |

## 1. Przygotowanie
- [ ] Rozpakować archiwum (małe dane: `train0/`, `test0/`, po 1 k odczytów) i uruchomić `evaluate.py` na przykładowym `output.tsv` (oczekiwane AUC ≈ 0.59)
- [ ] Zalogować się na serwer studencki i obejrzeć pełne dane (`/home/staff/iinf/ajank/adg`)
- [ ] Parser plików TSV (kolumna 1: plik FASTA, kolumna 2: klasa)
- [ ] Strumieniowe czytanie `.fasta.gz` (bez trzymania wszystkich odczytów w pamięci)
- [ ] Zasady na repo: `.gitignore` na dane, brak virtualenv, jeden plik `classifier.py` jako wynik końcowy

## 2. Sketching (rdzeń)
- [ ] Wybrać schemat sketchu (MinHash / bottom-k / FracMinHash / minimizery) i parametry (k, rozmiar lub próg)
- [ ] Własna implementacja na NumPy: kodowanie 2-bitowe, k-mery oknem przesuwnym, haszowanie (mmh3 albo własny hasz)
- [ ] Zdecydować o k-merach kanonicznych (nić + odwrotna komplementarna)
- [ ] Rozważyć filtrowanie k-merów ludzkich i zbyt pospolitych
- [ ] Zmieścić się w 1 GB RAM na pełnych danych (≥ 1 M odczytów po ~150 bp)

## 3. Klasyfikacja i scoring
- [ ] Miara podobieństwa sketch testowy vs treningowy (Jaccard lub containment, bo test ma 100 k odczytów, a trening 1 M)
- [ ] Agregacja do wyniku na klasę (średnia / max / top-n w klasie)
- [ ] Opcjonalnie: ważenie k-merów (w stylu IDF) albo model z scikit-learn na sketchach
- [ ] Zadbać, żeby wyniki były porównywalne między próbkami, bo AUC liczone jest per kolumna (klasa)
- [ ] Zapis `output.tsv`: nagłówek, kolumna 1 to nazwa pliku, dalej po jednej kolumnie na klasę

## 4. Walidacja
- [ ] Leave-one-out na zbiorze treningowym (tylko 2–3 próbki na klasę, więc ryzyko przeuczenia)
- [ ] Strojenie parametrów wyłącznie na treningu, test traktujemy jako końcowy sprawdzian
- [ ] Cele: AUC ≥ 0.6 (minimum), ≥ 0.7 i ≥ 0.75 (więcej punktów)
- [ ] Sprawdzić na pełnych danych treningowych i testowych oraz po dodaniu rozszerzonego zbioru (40 zbiorów)

## 5. Wydajność
- [ ] Zmierzyć czas i pamięć na pełnych danych
- [ ] Cel: ≤ 2 min na 1 M odczytów, < 1 GB RAM, w sumie < 5 h
- [ ] Wektoryzacja NumPy zamiast pętli po k-merach w czystym Pythonie

## 6. Dodatkowe elementy (po 1 pkt, każdy z powtórzeniami i wykresem średnia ± odch. std.)
- [ ] Trening próbkowany w dół (np. 10–100% odczytów każdego zbioru)
- [ ] Test próbkowany w dół (np. 10–100% odczytów każdego zbioru)
- [ ] Różne podzbiory 100 k odczytów losowane z oryginalnych dużych zbiorów z SRA (numery SRR)

## 7. Oddanie
- [ ] `classifier.py` (Python 3), kod na Moodle do 13.12
- [ ] Slajdy (opis podejścia + krótkie podsumowanie użycia AI) na Moodle do 14.12
- [ ] Plik z listą promptów do AI (jeśli ktoś korzystał)
- [ ] Opis zakresu użycia AI w rozwiązaniu (wymóg zadania)
- [ ] Każdy z zespołu rozumie kod, metody i wyniki (może być pytanie na prezentacji)
- [ ] Prezentacja na zajęciach 15.12

## Punktacja (max 15)
Wymagania minimalne i terminy: do 2 pkt. AUC na danych podstawowych: 1–2 pkt. AUC na danych rozszerzonych: 1–4 pkt. Czas: 1–2 pkt. Prezentacja: do 3 pkt. Dodatkowe elementy: po 1 pkt. Bonus za wielkość zespołu: 2 pkt dla 1 osoby, 1 pkt dla 2 osób.
