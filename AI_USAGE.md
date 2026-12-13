# AI usage

AI assistant used: Claude (Anthropic), through Claude Code.

## Scope

The AI was used as a helper, it helped with:

- **Pipeline design**
- **Project scaffold**
- **Implementing pipeline steps**
- **Testing and benchmarking**
- **README**
- **Improving and reviewing the code**

## Prompts

1. „Mam taki projekt w pdf. Rozpisz mi takie TODO co tu trzeba zrobić, opisz co trzeba zrobić w tym projekcie, w sensie na czym on polega” (załączniki: PDF z treścią zadania i archiwum ZIP z przykładowymi danymi)
2. „napisz mi TODO, które mam wkleić mojej drużynie na GITHUBA, co trzeba zrobić”
3. „dobra to zróbmy to po kolei, razem, zaczynając od początku. Ja wezme na siebie Sketching (rdzeń), Scoring / klasyfikacja, Walidacja i eksperymenty”
4. „jak przetestowac te pliki lokalnie jak nie moge ich wyslac przez ssh i nie moge ich otworzyc na linuxie”
5. (wklejony wynik `test_kmers.py` i `bench.py` z PowerShella)
6. (wklejony wynik poprawionego `bench.py`)
7. „a skad ja mam wziac pliki train1 i test1”
8. „a nie oplaca sie bardziej pobrac tych plikow z tego folderu ajank?”
9. „chce pobrac te pliki na moj komputer, bo latwiej mi bedzie na nich liczyc” (wklejone wersje numpy/sklearn na serwerze i rozmiar katalogu z danymi)
10. „zróbmy tak, żebyśmy pobrali wszystkie te pliki z serwera do mnie lokalnie i zebysmy obliczyli na tych plikach, bez skracania ani nic, oki?”
11. (wklejone wyniki: `run_eval.py` runda 2 i 3, `classifier.py` na pełnych danych z `evaluate.py`, `analyze.py`)
12. „w ogole nie mam analyze.py”
13. „jak pobrac z ssh do siebie na komputer te pliki”
14. „a ja to robilam lokalnie wszystko czy przez ssh”
15. „co mam zgrac chlopakom na githuba z moich plikow?”
16. „mam tylko takie pliki, bo reszty nie moglam znalezc”
17. „dobra to daj mi jeszcze raz komende co odpalic na studentsie na tych danych i jak te pliki wyslac na studentsa ode mnie lokalnie? i jak uruchomic downsample.py”
18. „moja nowa rozpakowana paczka jest w Downloads/AADG2_pliki”
19. (wklejony wynik uruchomienia `classifier.py` na serwerze studenckim: czas, pamięć)
20. (wklejony wynik `evaluate.py` dla wyniku z serwera)
21. „a jak puscic to downsample.py?”
22. (wklejone wyniki `downsample.py`: plik CSV i wykres)
23. „to ktore pliki wgrac na githuba?”


1. Read the assingmnet and the lecture slides and explain the goal of the assignment.
2. Analyze the existing codebase and rewrite `README.md` in English.
3. Replace custom NumPy hashing with the standard `mmh3` library.
4. Provide commands to test locally and run the full `train1`/`test1` benchmark on the `students` server from the repo root.
5. Suggest ways to simplify `canonical_kmer_hashes` so it is easier to read and explain.
6. Implement this simplified version.
7. Explain how `_LUT`, `iter_code_chunks`, and the rest of `classifier.py` work.
8. Review `classifier.py` for unnecessary boilerplate
9. Commit and push the refactored changes.
10. Conceptual question: why use `mmh3` instead of a random permutation of $[0, 4^k)$?
