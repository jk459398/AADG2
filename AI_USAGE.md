# Użycie AI w projekcie (Assignment 2)

> **Szkic do sprawdzenia i uzupełnienia przez zespół.** Zadanie wymaga zgłoszenia zakresu użycia AI oraz tego,
> żeby każdy z zespołu umiał wyjaśnić użyte metody, kod i wyniki. Jeśli ktoś z zespołu korzystał z AI w inny
> sposób, dopisz to tutaj i dodaj jego prompty.

## Zakres

- **Narzędzie:** Claude Sonnet 5.5 (Anthropic), interfejs claude.ai, rozmowa z 2–10 grudnia 2026.
- **Planowanie:** rozpisanie wymagań zadania na listę TODO i podział prac (rozmowa o treści PDF-a).
- **Kod (napisany przez AI na podstawie poleceń):** `classifier.py` (wczytywanie FASTA, wektorowe k-mery kanoniczne
  i hasz w NumPy, sketch FracMinHash, scoring IDF z normalizacją wiersza) oraz skrypty pomocnicze (`run_eval.py`,
  `analyze.py`, `downsample.py`, `test_kmers.py`, `test_downsample.py`, `bench.py`).
- **Decyzje metodyczne podpowiedziane przez AI:** FracMinHash zamiast pełnych profili k-merów (limit 1 GB pamięci),
  k-mery kanoniczne, normalizacja wiersza (bo AUC liczone jest per klasa po próbkach), ważenie IDF, porównanie wariantów
  (k, scale, filtr liczności, agregacja po klasie).
- **Weryfikacja:** AI sprawdzało poprawność na małych danych z archiwum (k-mery i hasze kontra naiwna implementacja
  w czystym Pythonie; ten sam wynik programu i `run_eval.py`; identyczne wyniki na Linuxie i Windowsie).
  Eksperymenty na pełnych danych (trzy rundy `run_eval.py`, uruchomienie `classifier.py`, `analyze.py`, `downsample.py`)
  były uruchamiane lokalnie na komputerze autorki, a program został dodatkowo uruchomiony na serwerze studenckim
  (pomiar czasu i pamięci oraz sprawdzenie wyniku). Wyniki trafiały z powrotem do rozmowy i na ich podstawie wybrano parametry.
- **Nie użyto AI do:** [uzupełnić, np. przygotowania slajdów, jeśli było robione samodzielnie].

## Lista promptów (autorka, w kolejności)

Treść wiadomości jest podana tak, jak została wpisana (bez poprawiania pisowni); wklejone wyniki z terminala opisano w nawiasach.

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
17. „czy to sa wszystkie pliki, ktore mam wstawic na githuba? czy to jest caly projekt zrobiony?”
18. „dobra to daj mi jeszcze raz komende co odpalic na studentsie na tych danych i jak te pliki wyslac na studentsa ode mnie lokalnie? i jak uruchomic downsample.py”
19. „moja nowa rozpakowana paczka jest w Downloads/AADG2_pliki”
20. (wklejony wynik uruchomienia `classifier.py` na serwerze studenckim: czas, pamięć)
21. (wklejony wynik `evaluate.py` dla wyniku z serwera)
22. „a jak puscic to downsample.py?”
23. (wklejone wyniki `downsample.py`: plik CSV i wykres)
24. „to ktore pliki wgrac na githuba?”
