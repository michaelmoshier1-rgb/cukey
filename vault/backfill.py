"""One-time: last season plus this season so far, from ESPN. Every finished game's score, DraftKings' open and
close, and its box score (possessions, who played, weather). No 15-minute history exists for these, but they give
the ratings a full year to learn from and the models thousands of open-to-close moves to train and test on.
Safe to re-run: games already stored with a result and box score are skipped.

Run:  python -m vault.backfill            (all sports, last season + this season)
      python -m vault.backfill nba ncaab   (some)"""
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from . import config as C, espn
from .record import _cur_lines, _open_lines
from .store import Store, grade
from .util import now_et

BATCH = 300


def backfill(sport, store, today, d0=None, d1=None):
    d = d0 or date.fromisoformat(C.SPORTS[sport]["season"])
    end = min(d1, today - timedelta(days=1)) if d1 else today - timedelta(days=1)
    finals = []
    while d <= end:
        e1 = min(d + timedelta(days=6), end)
        finals += [g for g in espn.scoreboard(sport, d, e1) if g["state"] == "final" and g["hs"] is not None]
        d = e1 + timedelta(days=1)
    todo = []
    for e in finals:
        rec, _ = store.get(sport, e["id"], e["start"])
        if rec is None or not rec.get("result") or not rec.get("box") or (not rec.get("close") and not rec.get("odds_tried")):
            todo.append(e)
    n_lines = 0
    for i in range(0, len(todo), BATCH):              # in batches: box scores are big, so never hold them all at once
        part = todo[i:i + BATCH]
        with ThreadPoolExecutor(8) as ex:
            sums = dict(zip([e["id"] for e in part], ex.map(lambda e: espn.summary(sport, e["id"]), part)))
        need = [e for e in part if not ((espn.odds_full((sums.get(e["id"]) or {}).get("pickcenter")) or {}).get("spread")
                                        or (espn.odds_full((sums.get(e["id"]) or {}).get("pickcenter")) or {}).get("total"))]
        with ThreadPoolExecutor(8) as ex:
            cores = dict(zip([e["id"] for e in need], ex.map(lambda e: espn.core_odds(sport, e["id"]), need)))
        for e in part:
            rec, month = store.get(sport, e["id"], e["start"])
            rec = rec or dict(id=e["id"], sport=sport, snaps=[], first_seen=None)
            rec.update(start=e["start"], home=e["home"], away=e["away"], neutral=e["neutral"], state="final", detail=e["detail"],
                       backfilled=True, result={"hs": e["hs"], "as": e["as_"]})
            if e.get("tv"):
                rec["tv"] = e["tv"]
            sm = sums.get(e["id"]) or {}
            if sm:
                box = espn.parse_box(sport, sm)
                if box:
                    rec["box"] = box
                w = espn.weather(sm)
                if w:
                    rec["weather"] = w
            so = (espn.odds_full(sm.get("pickcenter")) if sm else None) or e.get("odds")
            if not so or not (so.get("spread") or so.get("total")):
                so = cores.get(e["id"]) or so               # no DraftKings: every sportsbook's open/close, median
            rec["odds_tried"] = True
            if so and not rec.get("close"):
                rec["espn_open"] = _open_lines(so)
                rec["espn_close"] = _cur_lines(so)
                rec["close"] = dict(t=None, src="ESPN DraftKings close (backfill)", **rec["espn_close"])
                rec["grades"] = grade(rec["espn_close"], e["hs"], e["as_"])
                n_lines += 1
            store.put(sport, rec, month)
        del sums, cores
        store.flush()
    return len(finals), len(todo), n_lines


def main(argv):
    sports = [s for s in argv if s in C.SPORTS] or C.ORDER
    store, today = Store(), now_et().date()
    for sp in sports:
        if C.SPORTS[sp].get("tennis"):
            from . import kalshi
            print(sp, "Kalshi backfill:", kalshi.backfill(sp, store), flush=True)
            continue
        for a, b in C.OLDER_SEASONS.get(sp, []):
            n, new, nl = backfill(sp, store, today, date.fromisoformat(a), date.fromisoformat(b))
            print(f"{sp} {a[:4]} season: {n} finished games found, {new} added, {nl} with lines", flush=True)
        a, b = C.PREV_SEASON[sp]
        n, new, nl = backfill(sp, store, today, date.fromisoformat(a), date.fromisoformat(b))
        print(f"{sp} last season: {n} finished games found, {new} added, {nl} with lines", flush=True)
        n, new, nl = backfill(sp, store, today)
        print(f"{sp} this season: {n} finished games found, {new} added, {nl} with lines", flush=True)
        if sp == "ncaaf":
            from . import cfbd
            m, f = cfbd.fill(store, C.CFBD_YEARS)
            print(f"ncaaf: CollegeFootballData matched {m} games, filled lines for {f} that ESPN had none for", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
