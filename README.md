# automix

Automatyczny mix utworów klubowych: wyrównuje tempo, zgrywa bity, „jedynki” taktów
i frazy (8 taktów), robi przejścia z wymianą basu.

## Instalacja (macOS)
```
brew install python@3.12 rubberband
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

## Użycie
```
.venv/bin/automix analyze utwor.mp3
.venv/bin/automix mix a.mp3 b.mp3 c.mp3 --bpm 130 --bars 16 --click -o set.mp3
```
- `--bpm` tempo setu (domyślnie mediana utworów), `--bars` długość przejścia (8/16/32),
- `--click` dodatkowo `set-metronom.mp3`: klik na bicie, wyższy na „jedynce”, najwyższy na frazie,
- obok mixu powstaje `set.json` z raportem (tempo, przesunięcia, zgranie przejść w ms).

## Interfejs (przeglądarka)
```
.venv/bin/automix ui a.mp3 b.mp3 c.mp3 --bpm 130 -o ~/Music/automix/set.mp3
```
Otwiera http://127.0.0.1:8765 (tylko lokalnie). Każde przejście: odsłuch w pętli, suwak
przesunięcia B w ms (słychać od razu), „Auto” = korekta wg pomiaru, przesuwanie wejścia
B / wyjścia z A o takt lub frazę, długość przejścia, opcja „tylko basy”. Na końcu „Złóż mix”.

## Jak to działa
1. Siatka bitów `t(n) = phi + n·P` dopasowana do stopy w całym utworze (rozrzut zwykle ~1 ms).
2. „Jedynka” i fraza: krzywa zmian aranżacji na cechach z każdego bitu; wybór przesunięcia
   mod 4 i mod 32, które zbiera najwięcej zmian.
3. Zmiana tempa: Rubber Band (R3); siatka przeliczona z oryginału (t' = t / ratio).
4. Przejście: wyjście z A na początku frazy w końcówce, B od pierwszej frazy intro.
   Pierwsza połowa: B wchodzi bez basu; w połowie (na „jedynce”) wymiana basu; druga połowa: A gaśnie.
5. Kontrola: korelacja uderzeń obu utworów w przejściu (raport „zgranie bitów … ms”).

Testy: `.venv/bin/pytest -q` (syntetyczne utwory o znanej strukturze, `tests/synth.py`).
