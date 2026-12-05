"""One-time: this season so far, from ESPN. Every finished game's score plus DraftKings' open and close
(from each game's box score, which also gives possessions, who played and weather). No 15-minute history exists for these, but they seed the ratings and give the
model thousands of open-to-close moves to learn from on day one.

Run:  python -m vault.backfill            (all sports)
      python -m vault.backfill nba ncaab   (some)"""
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

from . import config as C, espn
from .record import _cur_lines, _open_lines
from .store import Store, grade
from .util import now_et


def backfill(sport, store, today):
    d = date.fromisoformat(C.SPORTS[sport]["season"])
    end = today - timedelta(days=1)
    finals = []
    while d <= end:
        d1 = min(d + timedelta(days=6), end)
        finals += [g for g in espn.scoreboard(sport, d, d1) if g["state"] == "final" and g["hs"] is not None]
        d = d1 + timedelta(days=1)
    todo = []
    for e in finals:
        rec, _ = store.get(sport, e["id"], e["start"])
        if rec is None or not rec.get("result") or not rec.get("box"):
            todo.append(e)
    with ThreadPoolExecutor(8) as ex:
        sums = dict(zip([e["id"] for e in todo], ex.map(lambda e: espn.summary(sport, e["id"]), todo)))
    odds = {k: espn.odds_full(v.get("pickcenter")) if v else None for k, v in sums.items()}
    n_lines = 0
    for e in todo:
        rec, month = store.get(sport, e["id"], e["start"])
        rec = rec or dict(id=e["id"], sport=sport, snaps=[], first_seen=None)
        rec.update(start=e["start"], home=e["home"], away=e["away"], neutral=e["neutral"], state="final", detail=e["detail"],
                   backfilled=True, result={"hs": e["hs"], "as": e["as_"]})
        sm = sums.get(e["id"]) or {}
        if sm:
            box = espn.parse_box(sport, sm)
            if box:
                rec["box"] = box
            w = espn.weather(sm)
            if w:
                rec["weather"] = w
        so = odds.get(e["id"]) or e.get("odds")
        if so:
            rec["espn_open"] = _open_lines(so)
            rec["espn_close"] = _cur_lines(so)
            rec["close"] = dict(t=None, src="ESPN DraftKings close (backfill)", **rec["espn_close"])
            rec["grades"] = grade(rec["espn_close"], e["hs"], e["as_"])
            n_lines += 1
        store.put(sport, rec, month)
    store.flush()
    return len(finals), len(todo), n_lines


def main(argv):
    sports = [s for s in argv if s in C.SPORTS] or C.ORDER
    store, today = Store(), now_et().date()
    for sp in sports:
        n, new, nl = backfill(sp, store, today)
        print(f"{sp}: {n} finished games found, {new} added, {nl} with DraftKings open/close")


if __name__ == "__main__":
    main(sys.argv[1:])
