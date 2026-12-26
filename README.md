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
Otwiera http://127.0.0.1:8765 (tylko lokalnie). U góry jest układ całego setu: każdy
utwór ma własny kolor i ścieżkę. Z tej osi wybierasz utwór, zmieniasz głośność,
wejście, wyjście i przesunięcie, a utwór przesuwasz swobodnie albo po bitach lub
taktach. Kliknij falę całego utworu, żeby wybrać moment, i puść utwór od tego miejsca. „Wyjście A tutaj” / „Wejście B tutaj” ustawia
przejście na wybraną frazę albo takt. Klik na fali przejścia puszcza mix od tego punktu.
Każdy utwór ma własny przedział wejścia i przedział wyjścia: początek, koniec i długość
od 2 bitów wzwyż, na przykład 5 s albo minutowe wejście całego bitu. Długości są
niezależne, więc wyjście jednego utworu może być krótkie, a wejście następnego długie.
Na fali widać oba przedziały i każdą krawędź da się przeciągnąć. Każde przejście ma
falę A/B, krzywe głośności i pasm (low / mid / high-mid / high), odsłuch mixu,
suwak przesunięcia B w ms, „Auto” jako korektę wg pomiaru oraz przesuwanie wejścia
i wyjścia o takt lub frazę. Głośność ustawiasz per utwór. Na końcu „Złóż mix”
składa cały set z tymi krzywymi. Spacja = graj/stop.

## Jak to działa
1. Siatka bitów `t(n) = phi + n·P` dopasowana do stopy w całym utworze (rozrzut zwykle ~1 ms).
2. „Jedynka” i fraza: krzywa zmian aranżacji na cechach z każdego bitu; wybór przesunięcia
   mod 4 i mod 32, które zbiera najwięcej zmian.
3. Zmiana tempa: Rubber Band (R3); siatka przeliczona z oryginału (t' = t / ratio).
4. Przejście: wyjście z A na początku frazy w końcówce, B od pierwszej frazy intro.
   Domyślnie: B wchodzi bez basu; w połowie wymiana basu; druga połowa: A gaśnie.
   W UI można narysować własne krzywe głośności i 4 pasm na całej długości przejścia.
5. Kontrola: korelacja uderzeń obu utworów w przejściu (raport „zgranie bitów … ms”).

Testy: `.venv/bin/pytest -q` (syntetyczne utwory o znanej strukturze, `tests/synth.py`).
