"""Locked bets: one per game per market, taken at the sport's lock time (its measured sweet spot, or 6h before
tip until that's known) when the model expects the line to move against one side by enough to beat the close
after vig. Locked once, live-tracked until tip, closed, graded, never changed."""
import os
from datetime import timedelta

from . import config as C
from .model import clv_ev, clv_of, cur_of, norm, predict_live, threshold
from .util import am_dec, load, parse_t, save

PATH = os.path.join(C.DATA, "bets.json")
CHECKED = os.path.join(C.DATA, "bets_checked.json")
INTRA = os.path.join(C.DATA, "clv_intraday")


def lock_cp(model):
    sw = ((model or {}).get("eval") or {}).get("sweet")
    if sw is None:
        return C.DEFAULT_LOCK_CP
    return "open" if sw == "open" else int(sw)


def slot_of(start, cp):
    """Scheduled lock time: tip minus the lock hours, on the 15-minute grid the runs use."""
    t = parse_t(start) - timedelta(hours=cp)
    return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)


BET_STATUSES = ("Medium", "High", "Proven")   # a market only bets once its walk-forward CLV says the edge is likely real


def ready(md):
    return isinstance(md, dict) and bool(md.get("weights")) and md.get("status") in BET_STATUSES


def lock_due(bets, checked, games, sport, models, ratings, now, fm=None):
    made = 0
    for g in games:
        if g.get("state") != "pre" or not g.get("snaps"):
            continue
        tip = parse_t(g["start"])
        hours = (tip - now).total_seconds() / 3600
        if hours <= 0:
            continue
        for mk, md in (models or {}).items():
            if not ready(md):
                continue
            key = f"{sport}|{g['id']}|{mk}"
            if key in bets or key in checked:
                continue
            cp = lock_cp(md)
            if cp == "open":
                if len(g["snaps"]) != 1:
                    checked[key] = now.isoformat(timespec="minutes")   # opened before the model wanted openers
                    continue
            elif hours > cp:
                continue
            checked[key] = now.isoformat(timespec="minutes")             # this game/market gets exactly one look
            p = predict_live(g, sport, mk, md, ratings.get(g["id"]), now, fm)
            if not p or abs(p["pred"]) < threshold(sport, mk) or p["exp_clv"] is None or p["exp_clv"] < C.SIGNAL_MIN_EXP_CLV:
                continue
            slot = (now if cp == "open" else slot_of(g["start"], cp)).isoformat(timespec="minutes")
            bets[key] = dict(key=key, sport=sport, gid=g["id"], mkt=mk, cp=cp, slot=slot, locked_at=now.isoformat(timespec="minutes"),
                             side=p["side"], line=p["line"], price=p["price"], cur=p["cur"], pred=p["pred"], edge=p["exp_clv"],
                             start=g["start"], date=tip.strftime("%Y-%m-%d"), game=f"{g['away']['abbr']} @ {g['home']['abbr']}",
                             away=g["away"]["abbr"], home=g["home"]["abbr"], away_logo=g["away"].get("logo"), home_logo=g["home"].get("logo"),
                             tv=g.get("tv"), units=C.UNIT, clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
            made += 1
    return made


def update(bets, games_by_id, now):
    for b in bets.values():
        g = games_by_id.get((b["sport"], b["gid"]))
        if not g:
            continue
        if g.get("tv") and not b.get("tv"):
            b["tv"] = g["tv"]
        cl = norm(b["mkt"], (g.get("close") or {}).get(b["mkt"]))
        if cl and not b["close_final"]:
            c = clv_of(b["mkt"], b["sport"], b["side"], b["cur"], cl)
            cp_ = cl[2] if b["side"] in ("away", "under") else cl[1]
            b.update(clv=round(c, 4) if c is not None else None, close=cl[0], close_price=cp_, close_final=True)
        elif not b["close_final"] and g.get("snaps"):
            cur = cur_of(g["snaps"][-1], b["mkt"])
            if cur:
                c = clv_of(b["mkt"], b["sport"], b["side"], b["cur"], cur)
                b["live_clv"] = round(c, 4) if c is not None else None
        r = g.get("result") or {}
        if b["result"] == "pending" and r.get("hs") is not None:
            hs, as_ = r["hs"], r["as"]
            if b["mkt"] == "ml":
                v = hs - as_
                win = (v > 0) if b["side"] == "home" else (v < 0)
            else:
                v = (hs - as_) + b["line"] if b["mkt"] == "spread" else (hs + as_) - b["line"]
                win = (v > 0) if b["side"] in ("home", "over") else (v < 0)
            res = "push" if v == 0 else "win" if win else "loss"
            b.update(result=res, profit=round(b["units"] * (am_dec(b["price"]) - 1), 4) if res == "win" else (-b["units"] if res == "loss" else 0.0),
                     final=f"{g['away']['abbr']} {as_:g} - {g['home']['abbr']} {hs:g}", graded_at=now.isoformat(timespec="minutes"))
        elif b["result"] == "pending" and r.get("postponed"):
            b.update(result="void", profit=0.0, graded_at=now.isoformat(timespec="minutes"))


def bet_day(now):
    d = now - timedelta(hours=C.DAY_RESET_HOUR)
    return d.strftime("%Y-%m-%d")


def record_intraday(bets, now):
    """Today's average CLV (live line before tip, the close after), one point per run, plus expected profit."""
    day = bet_day(now)
    today = [b for b in bets.values() if b["date"] == day and b["result"] != "void"]
    path = os.path.join(INTRA, f"{day}.json")
    hist = load(path, [])
    vals = [(b["clv"] if b["close_final"] else b["live_clv"], b) for b in today]
    vals = [(c, b) for c, b in vals if c is not None]
    if vals:
        evs = [clv_ev(c, b["price"]) * b["units"] for c, b in vals]
        pt = dict(t=now.isoformat(timespec="minutes"), avg=round(sum(c for c, _ in vals) / len(vals), 4), n=len(vals),
                  final=sum(1 for _, b in vals if b["close_final"]), xp=round(sum(evs), 3))
        if not hist or hist[-1]["t"] != pt["t"]:
            hist.append(pt)
            save(path, hist)
    return {"date": day, "points": hist}


def load_all():
    return load(PATH, {}), load(CHECKED, {})


def save_all(bets, checked):
    save(PATH, bets)
    save(CHECKED, checked)
