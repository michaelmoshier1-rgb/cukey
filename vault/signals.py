"""Paper signals: the model's live calls, logged once per game / market / checkpoint and graded at the close.
These are the out-of-sample record: CLV (vig included) when the line closes, then win/loss at the final."""
import os

from . import config as C
from .model import clv_of, norm, predict_live, threshold
from .util import load, save

PATH = os.path.join(C.DATA, "signals.json")


def log_live(sig, games, sport, models, ratings, now, fm=None):
    made = 0
    for g in games:
        if g.get("state") != "pre" or not g.get("snaps"):
            continue
        for mk, md in (models or {}).items():
            if not isinstance(md, dict) or md.get("status") in ("Learning", None):
                continue
            p = predict_live(g, sport, mk, md, ratings.get(g["id"]), now, fm)
            if not p or abs(p["pred"]) < threshold(sport, mk, md.get("target", "line")) or p["exp_clv"] is None or p["exp_clv"] < C.SIGNAL_MIN_EXP_CLV:
                continue
            key = f"{sport}|{g['id']}|{mk}|{p['cp']}"
            if key in sig:
                continue
            sig[key] = dict(key=key, sport=sport, gid=g["id"], mkt=mk, cp=p["cp"], side=p["side"], line=p["line"],
                            price=p["price"], cur=p["cur"], pred=p["pred"], exp_clv=p["exp_clv"], hours=p["hours"],
                            at=now.isoformat(timespec="minutes"), start=g["start"],
                            game=f"{g['away']['abbr']} @ {g['home']['abbr']}", away=g["away"]["abbr"], home=g["home"]["abbr"],
                            clv=None, result=None)
            made += 1
    return made


def grade_all(sig, games_by_id):
    for s in sig.values():
        g = games_by_id.get((s["sport"], s["gid"]))
        if not g:
            continue
        if s["clv"] is None and (g.get("close") or {}).get(s["mkt"]):
            c = clv_of(s["mkt"], s["sport"], s["side"], s["cur"], g["close"][s["mkt"]])
            s["clv"] = round(c, 4) if c is not None else None
            s["close"] = norm(s["mkt"], g["close"][s["mkt"]])[0]
        r = g.get("result") or {}
        if s["result"] is None and r.get("hs") is not None:
            hs, as_ = r["hs"], r["as"]
            if s["mkt"] == "ml":
                v = hs - as_
                win = v > 0 if s["side"] == "home" else v < 0
            elif s["mkt"] == "spread":
                v = (hs - as_) + s["line"]
                win = v > 0 if s["side"] == "home" else v < 0
            else:
                v = (hs + as_) - s["line"]
                win = v > 0 if s["side"] == "over" else v < 0
            s["result"] = "push" if v == 0 else ("win" if win else "loss")
            s["final"] = f"{g['away']['abbr']} {as_:g} - {g['home']['abbr']} {hs:g}"
        elif s["result"] is None and r.get("postponed"):
            s["result"] = "void"


def load_all():
    return load(PATH, {})


def save_all(sig):
    save(PATH, sig)
