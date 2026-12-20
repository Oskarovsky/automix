# automix — zasady projektu

Wspólne zasady: `~/Developer/CLAUDE.md`. Lokalna aplikacja (CLI, Python) do automatycznego
mixu muzyki klubowej. Repo tylko lokalne (bez GitHuba na razie), gałąź `main`.

## Środowisko
- Python 3.12 z Homebrew, venv w `.venv/`; zmiana tempa przez `rubberband` (Homebrew, CLI).
- MP3 czytane/zapisywane przez soundfile (libsndfile 1.2), bez ffmpeg.
- Testy: `.venv/bin/pytest -q`. Wyniki próbne: `~/Music/automix/`.

## Ważne decyzje (nie zepsuć)
- Do siatki używamy strumienia nowości na mocy LINIOWEJ (szczyt na uderzeniu); logarytmiczny
  daje szczyt ~12 ms za wcześnie — tylko do szukania tempa.
- Po zmianie tempa NIE szukamy siatki od nowa (łapała „i” między bitami) — przeliczamy
  z oryginału `t/ratio` i tylko doprecyzowujemy (`analyze(..., grid=...)`).
- Wybór fazy: `_best_grid` sprawdza przesunięcia o 1/4, 1/2, 3/4 bitu i bierze wyraźnie
  ciaśniejsze dopasowanie (reguła „siła stopy” zawodziła, np. CASHEW - Crazy).
- Kontrola zgrania 5–7 ms na prawdziwych utworach — prawdopodobnie różny kształt stóp,
  nie potwierdzone odsłuchem.
