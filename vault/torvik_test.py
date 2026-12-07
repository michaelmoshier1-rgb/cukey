"""One-off test: are Barttorvik's ratings sharper than Bet Slip's own NCAAB ratings?

Run from the Actions tab ("torvik test"). For every NCAAB game with a DraftKings opener and close (2023-24 season on):
  1. downloads (once, cached) Torvik's ratings as of that game's morning - no hindsight
  2. replays Bet Slip's exact walk-forward test (weekly refits on earlier games only, judged at the opener) with
     three fair-line models:  ours (today's) | torvik (Torvik's margin/total + home court) | both (ours + Torvik)
  3. scores each: how close its number is to the closing line (sharpness), and the CLV of the bets it would make
     at the opener with today's rules (spread gap 5+, total gap 6+)
Writes data/slip/torvik_test.json and prints a summary."""
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date, timedelta

import numpy as np

from . import config as C, slip as S, slip_ratings as SR, torvik as T
from .model import clv_of
from .store import Store
from .util import ncdf

OUT = os.path.join(C.DATA, "slip", "torvik_test.json")
VARIANTS = ("ours", "torvik", "both")


def feats(v, g, r, bt):
    hca = 0.0 if g.get("neutral") else r["hca"]
    if v == "ours":
        return S.xs(g, r, [0.0, 0.0]), S.xt(g, r, [0.0, 0.0])
    if v == "torvik":
        return [hca, bt["margin"]], [1.0, bt["total"]]
    return S.xs(g, r, [0.0, 0.0]) + [bt["margin"]], S.xt(g, r, [0.0, 0.0]) + [bt["total"]]


def run(log=print):
    games = Store().all(S.SP)
    pre, _, meta = SR.build(games)
    dates = sorted({g["start"][:10] for g in games if g.get("espn_open") and (g.get("result") or {}).get("hs") is not None})
    log(f"games {len(games)}, game days with openers {len(dates)}")
    snaps = T.ensure(dates, games, log)
    log(f"torvik snapshots available for {len(snaps)} of {len(dates)} days")
    rows = []
    for g in games:
        r, res = pre.get(g["id"]), g.get("result") or {}
        if not r or res.get("hs") is None or not r.get("d1") or r.get("n", 0) < 1:
            continue
        bt = T.lines(snaps.get(g["start"][:10]), g["home"]["id"], g["away"]["id"], True, 0.0)
        if not bt:
            continue
        rows.append(dict(d=g["start"][:10], g=g, r=r, bt=bt, ym=res["hs"] - res["as"], yt=res["hs"] + res["as"]))
    rows.sort(key=lambda x: x["d"])
    log(f"games with both ratings: {len(rows)}")
    weeks = defaultdict(list)
    for x in rows:
        dd = date.fromisoformat(x["d"])
        weeks[dd - timedelta(days=dd.weekday())].append(x)
    acc = {v: {mk: dict(err_close=[], err_open=[], err_res=[], bets=[], season=defaultdict(list)) for mk in ("spread", "total")} for v in VARIANTS}
    tr = []
    for wk in sorted(weeks):
        if len(tr) >= S.MIN_TRAIN:
            for v in VARIANTS:
                Xs = [feats(v, x["g"], x["r"], x["bt"]) for x in tr]
                w = dict(spread=S._fit([a for a, _ in Xs], [x["ym"] for x in tr]), total=S._fit([b for _, b in Xs], [x["yt"] for x in tr], True))
                for x in weeks[wk]:
                    g, r = x["g"], x["r"]
                    fs, ft = feats(v, g, r, x["bt"])
                    fr = dict(margin=float(np.dot(w["spread"], fs)), total=float(np.dot(w["total"], ft)))
                    o, c = g.get("espn_open") or {}, g.get("close") or {}
                    for mk in ("spread", "total"):
                        if not o.get(mk) or not c.get(mk) or o[mk][0] is None or c[mk][0] is None:
                            continue
                        a = acc[v][mk]
                        num = fr["margin"] if mk == "spread" else fr["total"]
                        cl = -c[mk][0] if mk == "spread" else c[mk][0]
                        op = -o[mk][0] if mk == "spread" else o[mk][0]
                        a["err_close"].append(abs(num - cl))
                        a["err_open"].append(abs(op - cl))
                        a["err_res"].append(abs(num - (x["ym"] if mk == "spread" else x["yt"])))
                        if not S.eligible(mk, r):
                            continue
                        side, gap = S.pick(mk, fr, o[mk])
                        if gap < S.RULES[mk]["min_gap"]:
                            continue
                        clv = clv_of(mk, S.SP, side, o[mk], c[mk])
                        if clv is not None:
                            a["bets"].append(clv)
                            a["season"][str(T.season_of(x["d"]))].append(clv)
        tr += weeks[wk]
    out = dict(games=len(rows), days=len(snaps), variants={})
    for v in VARIANTS:
        out["variants"][v] = {}
        for mk in ("spread", "total"):
            a = acc[v][mk]
            b = a["bets"]
            m = float(np.mean(b)) if b else None
            se = float(np.std(b, ddof=1) / math.sqrt(len(b))) if len(b) > 2 else None
            out["variants"][v][mk] = dict(
                games=len(a["err_close"]),
                mae_to_close=round(float(np.mean(a["err_close"])), 3) if a["err_close"] else None,
                opener_mae_to_close=round(float(np.mean(a["err_open"])), 3) if a["err_open"] else None,
                mae_to_result=round(float(np.mean(a["err_res"])), 3) if a["err_res"] else None,
                bets=len(b), clv=round(m, 4) if m is not None else None, total_clv=round(sum(b), 2),
                p=round(ncdf(m / se), 3) if se else None,
                by_season={s: dict(n=len(x), clv=round(float(np.mean(x)), 4)) for s, x in sorted(a["season"].items())})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    for v in VARIANTS:
        for mk in ("spread", "total"):
            x = out["variants"][v][mk]
            log(f"{v:7s} {mk:6s}: off the close by {x['mae_to_close']} (opener {x['opener_mae_to_close']}) | "
                f"bets {x['bets']} CLV {x['clv']} total {x['total_clv']} p {x['p']} | {x['by_season']}")
    return out


if __name__ == "__main__":
    run()
    sys.exit(0)
