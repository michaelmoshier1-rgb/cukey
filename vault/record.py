"""Every 15 minutes: read each sport's DraftKings lines, store any change, lock the close at tip, grade finals."""
from datetime import timedelta

from . import config as C, espn
from .store import as_lines, grade, reading
from .util import parse_t


def _open_lines(odds):
    out = {}
    for mk in ("spread", "total", "ml"):
        v = (odds.get(mk) or {}).get("open")
        if v:
            out[mk] = v
    return out


def _cur_lines(odds):
    out = {}
    for mk in ("spread", "total", "ml"):
        v = (odds.get(mk) or {}).get("cur")
        if v:
            out[mk] = v
    return out


def update_sport(store, sport, now):
    if C.SPORTS[sport].get("tennis"):
        from . import kalshi
        return kalshi.update(store, sport, now)
    cfg = C.SPORTS[sport]
    d0 = (now - timedelta(days=1)).date()
    d1 = (now + timedelta(days=cfg["ahead"])).date()
    games = espn.scoreboard(sport, d0, d1)
    stamp = now.isoformat(timespec="minutes")
    n_new = n_moves = n_final = 0
    for e in games:
        rec, month = store.get(sport, e["id"], e["start"])
        if rec is None:
            rec = dict(id=e["id"], sport=sport, snaps=[], first_seen=stamp)
            n_new += 1
        rec.update(start=e["start"], home=e["home"], away=e["away"], neutral=e["neutral"],
                   state=e["state"], detail=e["detail"])
        if e.get("tv"):
            rec["tv"] = e["tv"]
        odds = e.get("odds")
        if odds and not rec.get("espn_open"):
            rec["espn_open"] = _open_lines(odds)
        if e["state"] == "pre" and parse_t(e["start"]) > now:
            r = reading(odds)
            if r is not None:
                if not rec["snaps"] or rec["snaps"][-1][1:] != r:
                    rec["snaps"].append([stamp] + r)
                    n_moves += 1
                rec["checked"] = stamp
        elif not rec.get("close") and rec["snaps"]:
            # the game has started: the last reading before tip is the close
            last = rec["snaps"][-1]
            rec["close"] = dict(t=last[0], src="last 15-min reading before tip", **as_lines(last))
        if e["state"] == "final" and not rec.get("result") and e["hs"] is not None \
                and (now - parse_t(e["start"])).total_seconds() >= C.FINAL_AFTER_H * 3600:
            sm = espn.summary(sport, e["id"])
            so = espn.odds_full(sm.get("pickcenter")) if sm else None
            if not so or not (so.get("spread") or so.get("total")):
                so = espn.core_odds(sport, e["id"]) or so     # no DraftKings line: every sportsbook's, median
            if sm:
                box = espn.parse_box(sport, sm)
                if box:
                    rec["box"] = box
                w = espn.weather(sm)
                if w and not rec.get("weather"):
                    rec["weather"] = w
            if so:
                rec["espn_close"] = _cur_lines(so)
                if not rec.get("espn_open"):
                    rec["espn_open"] = _open_lines(so)
            if not rec.get("close") and rec.get("espn_close"):
                rec["close"] = dict(t=None, src="ESPN DraftKings close (no 15-min reading)", **rec["espn_close"])
            rec["result"] = {"hs": e["hs"], "as": e["as_"]}
            if rec.get("close"):
                rec["grades"] = grade({k: v for k, v in rec["close"].items() if k in ("spread", "total", "ml")}, e["hs"], e["as_"])
            n_final += 1
        if e["state"] == "off" and not rec.get("result"):
            rec["result"] = {"hs": None, "as": None, "postponed": True}
        store.put(sport, rec, month)
    return dict(games=len(games), new=n_new, moves=n_moves, finals=n_final)
