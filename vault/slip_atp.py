"""ATP + WTA CLV on Bet Slip (ATP from Dec 28 2026, WTA from Dec 28 2026 at a 3-point cutoff): a moneyline model that predicts how far Kalshi's ATP price will move from
the opener to the close, and bets the side the move should go toward when the predicted move is 2+ win-% points.

Walk-forward test (Cukey's Kalshi ATP data, Jun 2025 - Dec 2026, each month graded with a model trained only on
earlier months): predicted vs actual move correlation +0.21; with a 2-point cutoff, 225 bets, avg CLV +0.87%,
56% beat the close, ROI +3.7%, 9 of 13 months up. Smaller predicted moves lose to the opening vig.

Features (all known at the open): opening no-vig win %, its overround, Elo / point-model / Cukey-model win % vs the
opener (log-odds gaps), experience, best-of-5, surface, Elo rank tier; for each player: form vs what their opening
prices implied (last 10), days off, played yesterday, matches in the last 7 days, win streak, matches on file; and
the home-minus-away gaps of form, rest and load. Ridge regression (alpha 10), refit each day on every finished match
with an opener and a close.

Each match is judged once, the first run that sees its Kalshi opener (skipped if the price has already moved more
than 1.5 win-% points off it). 1u flat. Nothing is backfilled: Results fill only from bets locked live and graded."""
import math
import os
import traceback
from collections import defaultdict
from datetime import datetime

import numpy as np

from . import config as C
from . import tennis as T
from .util import load, parse_t, save

OUT = os.path.join(C.DOCS, "slip.json")
# per tour: predicted-move cutoff (home win %, no-vig, open -> close) and its walk-forward test
TOURS = {"atp": dict(min_move=0.02, label="ATP", test=dict(clv=0.0087, n=225, beat=0.56, roi=0.037, note="walk-forward Jun 2025 - Dec 2026")),
         "wta": dict(min_move=0.03, label="WTA", test=dict(clv=0.0093, n=247, beat=0.50, roi=0.061, note="walk-forward Jun 2025 - Nov 2026"))}
MAX_DRIFT = 0.015        # skip if the price has already moved this far off the opener
ALPHA = 10.0
MIN_TRAIN = 800
UNIT = 1.0
MODEL_V = 1


def _ap(a):
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def _ok(m):
    return bool(m) and None not in m[:2] and min(abs(x) for x in m[:2]) >= 100 and _ap(m[0]) != _ap(m[1])


def _nv(m):
    return _ap(m[0]) / (_ap(m[0]) + _ap(m[1]))


def _lg(q):
    q = max(min(q, .999), .001)
    return math.log(q / (1 - q))


def _dec(a):
    return 1 + (a / 100 if a > 0 else 100 / -a)


def _ml(snap):
    return [snap[7], snap[8]] if snap and len(snap) >= 9 and snap[7] is not None and snap[8] is not None else None


def features(games, pre, pct):
    """{game id: (feature vector, opener, close or None)} for every game with a Kalshi opener, in time order; player
    form / rest built only from matches that started before each game."""
    hist = defaultdict(list)
    out = {}
    for g in sorted(games, key=lambda g: g["start"]):
        pr = pre.get(g["id"])
        h, a = T.key(g["home"].get("name") or g["home"].get("short")), T.key(g["away"].get("name") or g["away"].get("short"))
        o = (g.get("espn_open") or {}).get("ml")
        c = (g.get("close") or {}).get("ml")
        t = parse_t(g["start"])
        r = g.get("result") or {}
        if pr and _ok(o):
            qo = _nv(o)
            f = [_lg(qo), _ap(o[0]) + _ap(o[1]) - 1, _lg(pr["p_elo"]) - _lg(qo), _lg(pr["p"]) - _lg(qo),
                 (_lg(pr["p_point"]) - _lg(qo)) if pr.get("p_point") is not None else 0.0,
                 math.log1p(pr.get("games") or 0), 1.0 if pr.get("bo") == 5 else 0.0,
                 {"hard": 0, "clay": 1, "grass": 2}.get(pr.get("surface"), 0), 1.0]   # rank-tier slot kept constant (no look-ahead)
            for who in (h, a):
                hs = hist[who]
                last10 = hs[-10:]
                form = sum(w - e for _, w, e in last10) / len(last10) if last10 else 0.0
                days = (t - hs[-1][0]).total_seconds() / 86400 if hs else 30.0
                n7 = sum(1 for x in hs if (t - x[0]).days < 7)
                streak = 0
                for _, w, _ in reversed(hs):
                    if w != 1:
                        break
                    streak += 1
                f += [form, min(days, 30), 1.0 if days < 1.5 else 0.0, n7, streak, len(hs)]
            hf, af = f[9:15], f[15:21]
            f += [hf[0] - af[0], hf[1] - af[1], hf[3] - af[3]]
            out[g["id"]] = (f, o, c if _ok(c) else None)
        if g.get("state") == "final" and r.get("hs") is not None and r["hs"] != r["as"]:
            qh = _nv(o) if _ok(o) else (pr["p_elo"] if pr else 0.5)
            hw = r["hs"] > r["as"]
            hist[h].append((t, 1 if hw else 0, qh))
            hist[a].append((t, 0 if hw else 1, 1 - qh))
    return out


def fit(X, y):
    """Ridge with an intercept (same as sklearn Ridge(alpha) on raw features)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    mx, my = X.mean(0), y.mean()
    Xc = X - mx
    w = np.linalg.solve(Xc.T @ Xc + ALPHA * np.eye(X.shape[1]), Xc.T @ (y - my))
    return dict(w=[float(v) for v in w], b=float(my - mx @ w))


def predict(md, f):
    return float(np.dot(md["w"], f) + md["b"])


def _ranks(table):
    el = [r for r in table if (r.get("games") or 0) >= 10]
    el.sort(key=lambda r: -(r.get("elo") or 0))
    n = len(el)
    return {r["id"]: i / n for i, r in enumerate(el)} if n else {}


def grade(bets, by_id, now):
    for b in bets.values():
        g = by_id.get(b["gid"])
        if not g:
            continue
        side_home = b["side"] == "home"
        c = (g.get("close") or {}).get("ml")
        if _ok(c) and not b["close_final"]:
            q = _nv(c)
            b.update(clv=round((q if side_home else 1 - q) - _ap(b["price"]), 4), close=None, close_final=True,
                     close_price=c[0] if side_home else c[1])
        elif not b["close_final"] and g.get("snaps"):
            cur = _ml(g["snaps"][-1])
            if _ok(cur):
                q = _nv(cur)
                b["live_clv"] = round((q if side_home else 1 - q) - _ap(b["price"]), 4)
        r = g.get("result") or {}
        if b["result"] == "pending" and g.get("state") == "final" and r.get("hs") is not None and r["hs"] != r["as"]:
            win = (r["hs"] > r["as"]) == side_home
            b.update(result="win" if win else "loss", profit=round(b["units"] * (_dec(b["price"]) - 1), 4) if win else -b["units"],
                     final=f"{g['away'].get('abbr') or g['away'].get('short')} {r['as']:g} - {g['home'].get('abbr') or g['home'].get('short')} {r['hs']:g}",
                     graded_at=now.isoformat(timespec="minutes"))
        elif b["result"] == "pending" and (r.get("postponed") or (g.get("state") == "final" and r.get("hs") is None)):
            b.update(result="void", profit=0.0, graded_at=now.isoformat(timespec="minutes"))


def run(store, now, SP="atp"):
    cfg = TOURS[SP]
    MIN_MOVE = cfg["min_move"]
    DIR = os.path.join(C.DATA, "slip_atp" if SP == "atp" else f"slip_{SP}_clv")
    P_BETS, P_DEC, P_MODEL, P_STATE = (os.path.join(DIR, f) for f in ("bets.json", "decided.json", "model.json", "state.json"))
    os.makedirs(DIR, exist_ok=True)
    state = load(P_STATE, {})
    state.setdefault("live_from", now.isoformat(timespec="minutes"))
    games = store.all(SP)
    pre, table = T.build(games, SP, with_table=True)
    pct = _ranks(table)
    F = features(games, pre, pct)
    today = now.strftime("%Y-%m-%d")
    md = load(P_MODEL, {})
    if md.get("date") != today or md.get("v") != MODEL_V:
        rows = [(f, _nv(c) - _nv(o)) for gid, (f, o, c) in F.items() if c is not None]
        if len(rows) >= MIN_TRAIN:
            md = dict(fit([r[0] for r in rows], [r[1] for r in rows]), date=today, v=MODEL_V, n=len(rows))
            save(P_MODEL, md)
    bets, decided = load(P_BETS, {}), load(P_DEC, {})
    stamp = now.isoformat(timespec="minutes")
    new = []
    if md.get("w"):
        for g in games:
            gid = g["id"]
            if gid in decided or gid not in F or g.get("state") != "pre" or parse_t(g["start"]) <= now:
                continue
            f, o, _ = F[gid]
            cur = _ml(g["snaps"][-1]) if g.get("snaps") else o
            cur = cur if _ok(cur) else o
            mv = predict(md, f)
            decided[gid] = dict(at=stamp, pred=round(mv, 4))
            if abs(_nv(cur) - _nv(o)) > MAX_DRIFT:
                decided[gid]["why"] = "moved off the opener"
                continue
            if abs(mv) < MIN_MOVE:
                continue
            side = "home" if mv > 0 else "away"
            price = cur[0] if side == "home" else cur[1]
            ab = lambda t: t.get("short") or t.get("abbr") or t.get("name")
            b = dict(key=f"{SP}|{gid}|ml|{side}", sport=SP, gid=gid, mkt="ml", slot=stamp, locked_at=stamp, lock_rule="opener",
                     side=side, line=None, price=price, cur=[None, cur[0], cur[1]], open=[o[0], o[1]], pred=round(mv, 4),
                     edge=round(abs(mv) - (_ap(price) - (_nv(cur) if side == "home" else 1 - _nv(cur))), 4),
                     start=g["start"], date=g["start"][:10], game=f"{ab(g['away'])} @ {ab(g['home'])}",
                     away=ab(g["away"]), home=ab(g["home"]), tv=g.get("tv"), units=UNIT, track=False,
                     clv=None, live_clv=None, close_final=False, close=None, result="pending", profit=None, graded_at=None)
            bets[b["key"]] = b
            new.append(b)
    grade(bets, {g["id"]: g for g in games}, now)
    save(P_BETS, bets)
    save(P_DEC, decided)
    state.update(last=stamp, locked=len(new), model_n=md.get("n"))
    save(P_STATE, state)
    out = load(OUT, {})
    if out:
        try:
            if not any(s.get("key") == SP for s in out.get("sports") or []):
                out.setdefault("sports", []).append(dict(key=SP, label=cfg["label"], spread=False))
            out["bets"] = sorted([b for b in out.get("bets") or [] if b.get("sport") != SP] + list(bets.values()),
                                 key=lambda b: (b["date"], b["start"], b["key"]))
            out["live_markets"] = sorted(set(out.get("live_markets") or []) | {f"{SP}|ml"})
            import importlib.util
            spec = importlib.util.spec_from_file_location("vault._slip_atp_engine", os.path.join(os.path.dirname(__file__), "slip.py"))
            E = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(E)
            E.SP, E.LIVE, E.LIVE_GROUPS = SP, {(SP, "ml")}, [(SP, "ml")]
            E.RULES = dict(E.RULES, ml=dict(min_gap=MIN_MOVE * 100))
            lm, lh = E.live_models(list(bets.values()), {(SP, g["id"]): g for g in games}, now, None)
            ms = lm.get(SP) or {}
            ms.setdefault("ml", {})
            ms["ml"].update(tracking=False, live=True, rule_text=f"Kalshi line predicted to move {MIN_MOVE * 100:g}+ win-% pts from the opener",
                            test=cfg["test"])
            out["history"] = [h for h in out.get("history") or [] if h.get("sport") != SP] + lh
            out.setdefault("models", {})[SP] = ms
            save(OUT, out)
        except Exception:
            traceback.print_exc()
    return dict(locked=len(new), bets=len(bets), new=new, model_n=md.get("n"))
