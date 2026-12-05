# Cukey

Records every DraftKings spread, total and moneyline (via ESPN) for NFL, NCAAF, NBA, NCAAB and NHL every 15 minutes,
from open to tip, plus injury reports, box scores and weather. Builds its own team ratings (KenPom-style efficiency,
points, Elo, form, rest), prices every game (fair spread / total / win %), learns how lines move toward that number,
and locks bets at each sport's best time before tip, scored by CLV after vig.

- `vault/ratings.py` team ratings   - `vault/news.py` injuries & player value   - `vault/fair.py` fair-line model
- `vault/model.py` line-movement model (spreads, totals, moneylines)   - `vault/bets.py` locked bets

Page: https://michaelmoshier1-rgb.github.io/cukey/

- `data/games/` every game, every line reading, close and result (one file per sport per month)
- `data/bets.json` every locked bet (Plays / Bet Log / Results tabs)
- `data/clv_intraday/` today's CLV through the day
- `data/model/` the line-movement model (refit daily) and its history
- `data/signals.json` paper signals at every checkpoint
- `exports/` CSVs of every game and every line reading

Runs: `python -m vault.run` (every 15 min), `python -m vault.backfill` (season to date, once).

A sport/market only locks bets once its model is proven out of sample (status Medium or better).
Until then, Cukey records and learns.
