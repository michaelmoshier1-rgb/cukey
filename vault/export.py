"""CSV exports for analysis / modeling outside this repo (written once a day).
  exports/<sport>_games.csv          one row per game: open, close, final score, grades, rating line
  exports/<sport>/<YYYY-MM>_lines.csv every 15-min line reading"""
import csv, os

from . import config as C
from .store import SNAP_KEYS

GAME_COLS = ["id", "date", "start", "away", "home", "neutral", "state",
             "open_spread", "open_spread_home_price", "open_spread_away_price", "open_total", "open_over", "open_under", "open_ml_home", "open_ml_away",
             "close_spread", "close_spread_home_price", "close_spread_away_price", "close_total", "close_over", "close_under", "close_ml_home", "close_ml_away",
             "close_source", "close_time", "home_score", "away_score", "spread_result", "total_result", "ml_result",
             "readings", "first_seen", "rating_line", "rating_total"]


def _v(d, mk, i):
    v = (d or {}).get(mk)
    return v[i] if v and len(v) > i else ""


def export(store, ratings_by_sport):
    os.makedirs(C.EXPORTS, exist_ok=True)
    for sp in C.ORDER:
        games = sorted(store.all(sp), key=lambda g: g["start"])
        rt = ratings_by_sport.get(sp, {})
        with open(os.path.join(C.EXPORTS, f"{sp}_games.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(GAME_COLS)
            for g in games:
                o, c, r, gr = g.get("espn_open") or {}, g.get("close") or {}, g.get("result") or {}, g.get("grades") or {}
                ra = rt.get(g["id"]) or {}
                w.writerow([g["id"], g["start"][:10], g["start"], g["away"]["abbr"], g["home"]["abbr"], int(bool(g.get("neutral"))), g.get("state"),
                            _v(o, "spread", 0), _v(o, "spread", 1), _v(o, "spread", 2), _v(o, "total", 0), _v(o, "total", 1), _v(o, "total", 2), _v(o, "ml", 0), _v(o, "ml", 1),
                            _v(c, "spread", 0), _v(c, "spread", 1), _v(c, "spread", 2), _v(c, "total", 0), _v(c, "total", 1), _v(c, "total", 2), _v(c, "ml", 0), _v(c, "ml", 1),
                            c.get("src", ""), c.get("t") or "", r.get("hs", ""), r.get("as", ""), gr.get("spread", ""), gr.get("total", ""), gr.get("ml", ""),
                            len(g.get("snaps", [])), g.get("first_seen") or "", ra.get("line", ""), ra.get("total", "")])
        by_month = {}
        for g in games:
            for s in g.get("snaps", []):
                by_month.setdefault(g["start"][:7], []).append([g["id"], g["away"]["abbr"], g["home"]["abbr"], g["start"]] + s)
        os.makedirs(os.path.join(C.EXPORTS, sp), exist_ok=True)
        for m, rows in by_month.items():
            with open(os.path.join(C.EXPORTS, sp, f"{m}_lines.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["game_id", "away", "home", "start", "time", "spread_home", "spread_home_price", "spread_away_price",
                            "total", "over_price", "under_price", "ml_home", "ml_away"])
                w.writerows(rows)
