"""The line-movement model: predicts how far a line will move between now and the close.

For every stored game it looks at the line at fixed checkpoints (at open, then 48/24/12/6/3/1 hours before tip)
and learns, from games that have closed, how much of the move to the close was predictable from:
  - the gap between Cukey's fair line (ratings + injuries + rest + form + weather: see fair.py) and the market:
    sharp money pushes lines toward the right number, so a market that's off our number tends to move toward it
  - injury news since the open, in points (a starter ruled out after the line opened moves it)
  - how far the line has already moved (momentum), which side the book is shading with the price
  - how big the line is, and how long until tip
Three markets: spreads, totals and moneylines (moneylines in win-probability points, no vig).
A ridge regression refit once a day on everything recorded so far, so the weights change as data piles up.
Accuracy is measured walk-forward: each test day is predicted by a model trained only on earlier days.
A call = the side to take NOW so the close is likely to be worse for everyone after you (positive CLV after vig).
Spreads and totals are measured with the price folded in (eff_level): 6.5 at -110 moving to 6.5 at -135 is a move."""
import math
from datetime import timedelta

import numpy as np

from . import config as C, fair, news
from .store import SNAP_KEYS
from .util import am_dec, am_prob, devig, ml_probs, ncdf, nppf, parse_t

MARKETS = ("spread", "total", "ml")
NUM_CP = [c for c in C.CHECKPOINTS if isinstance(c, int)]
OPEN_CP = [c for c in C.CHECKPOINTS if isinstance(c, str) and c != "open"]
_CPF = [(f"h{c}", f"{c}h before tip", f"1 when the line is read {c} hours before tip (vs. at open).") for c in NUM_CP] + \
       [(c, f"{c[1:]}h after open", f"1 when the line is read {c[1:]} hours after lines open (vs. at open).") for c in OPEN_CP]
FEATURES = {
    "spread": [("bias", "Baseline drift", "How spreads drift on average with nothing else known."),
               ("gap", "Fair-line gap", "Cukey's fair spread minus the market's, weighted by how many games the ratings have seen. Positive weight = the market moves toward our number."),
               ("news", "Injury news", "How much our fair spread has moved on injury reports since the line opened (points)."),
               ("move", "Momentum", "Points the line has already moved since it opened. Positive = moves keep going; negative = they snap back."),
               ("skew", "Price shading", "How much more the book charges on one side (no-vig probability minus 50%, x10)."),
               ("size", "Line size", "Spread size in 10s."),
               ("fav", "Home favorite", "1 when the home team is favored.")] + _CPF,
    "total": [("bias", "Baseline drift", "How totals drift on average with nothing else known."),
              ("gap", "Fair-total gap", "Cukey's fair total minus the market's, weighted by rating maturity."),
              ("news", "Injury & weather news", "How much our fair total has moved on injuries/weather since the open (points)."),
              ("move", "Momentum", "Points the total has already moved since it opened."),
              ("skew", "Price shading", "Over no-vig probability minus 50%, x10."),
              ("size", "Total level", "Total vs league average, in 10s.")] + _CPF,
    "ml": [("bias", "Baseline drift", "How moneylines drift on average (win-probability points)."),
           ("gap", "Fair win% gap", "Cukey's home win % minus the market's no-vig %, in points, weighted by rating maturity."),
           ("news", "Injury news", "How much our home win % has moved on injury reports since the open."),
           ("move", "Momentum", "Win-% points the moneyline has already moved since it opened."),
           ("size", "Favorite size", "How far from a coin flip the market is, in 10s of %.")] + _CPF,
}


def bucket(hours):
    """Nearest checkpoint (on a log scale) to how far out a game is."""
    h = max(hours, 0.25)
    return min(NUM_CP, key=lambda c: abs(math.log(h / c)))


def cur_of(s, mk):
    """Market line from a snapshot row: spread/total [line, price_a, price_b]; ml [None, home, away]."""
    if mk == "spread":
        return [s[1], s[2], s[3]] if s[1] is not None else None
    if mk == "total":
        return [s[4], s[5], s[6]] if s[4] is not None else None
    if len(s) > 8 and s[7] is not None and s[8] is not None:
        return [None, s[7], s[8]] + ([s[9]] if len(s) > 9 and s[9] is not None else [])   # soccer adds the draw
    return None


def norm(mk, x):
    """Closes / openers store moneylines as [home, away] (soccer: [home, away, draw]): make them [None, home, away]
    (soccer: [None, home, away, draw]) like everything else."""
    if not x:
        return None
    if mk == "ml":
        if len(x) == 2:
            return [None, x[0], x[1]]
        if len(x) == 3 and x[0] is not None:        # stored soccer moneyline [home, away, draw] (normalized ones start with None)
            return [None, x[0], x[1], x[2]]
    return x


def opened_at(g):
    """When this game's line went up, if Cukey saw it on the board before it had one."""
    s = g.get("snaps") or []
    if not s or not g.get("first_seen") or s[0][0] <= g["first_seen"]:
        return None
    return parse_t(s[0][0])


def _line_at(g, cp):
    """{mk: line} as of a checkpoint, plus the time it was read. 'open' = ESPN's DraftKings opener."""
    if cp == "open":
        o = g.get("espn_open") or {}
        if not o and g.get("snaps"):
            s = g["snaps"][0]
            return {mk: cur_of(s, mk) for mk in MARKETS}, s[0]
        return {mk: norm(mk, o.get(mk)) for mk in MARKETS}, None
    tip = parse_t(g["start"])
    if isinstance(cp, str):                         # oN: N hours after the line opened, only for openings Cukey watched
        t0 = opened_at(g)
        if t0 is None:
            return None, None
        cut_t = t0 + timedelta(hours=int(cp[1:]))
        if cut_t >= tip:
            return None, None
        cut = cut_t.isoformat(timespec="minutes")
        s = [x for x in g["snaps"] if x[0] <= cut][-1]
        return {mk: cur_of(s, mk) for mk in MARKETS}, cut
    cut = (tip - timedelta(hours=cp)).isoformat(timespec="minutes")
    snaps = [s for s in g.get("snaps", []) if s[0] <= cut]
    if not snaps or parse_t(g["snaps"][0][0]) > tip - timedelta(hours=cp):
        return None, None
    s = snaps[-1]
    return {mk: cur_of(s, mk) for mk in MARKETS}, cut


def _open(g, mk, sport, target="price"):
    """The opener, as the model measures it (price-adjusted or the number alone)."""
    o = norm(mk, (g.get("espn_open") or {}).get(mk))
    if not o:
        for s in g.get("snaps", []):
            o = cur_of(s, mk)
            if o:
                break
    if not o:
        return None
    return lvl(mk, sport, o, target)


# ---------- low-scoring totals (NHL, soccer): goals come one at a time, so convert between lines with a Poisson
# count, not a bell curve. Under 6.5 -135 and under 5.5 +114 are close to the same bet: the gap is just P(exactly 6).
DISCRETE_TOTALS = {"nhl", "epl"}


def _p_over(lam, line):
    """P(total > line) and P(total == line) for Poisson(lam) goals."""
    k_max = int(math.floor(line))
    cdf, pk, pmf = 0.0, math.exp(-lam), 0.0
    for k in range(k_max + 1):
        if k > 0:
            pk *= lam / k
        cdf += pk
        if k == line:
            pmf = pk
    return 1 - cdf, pmf


def _q_over(lam, line):
    over, push = _p_over(lam, line)
    return over / (1 - push) if push < 1 else 0.5


def pois_lam(line, q_over):
    """The expected goals that make P(over `line`) equal the no-vig over % (pushes on whole lines excluded)."""
    lo, hi = 0.05, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _q_over(mid, line) < q_over:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def eff_level(mk, sport, cur):
    """The market's number with the price folded in, in points. A total of 6.5 with the over at -130 is really ~6.7:
    the median the prices imply (line + SD x z of the no-vig over %). Spreads likewise for the home margin (as a
    home line). Moneylines are already no-vig win %. So a move from -110 to -130 on the same number counts as a move."""
    if mk == "ml":
        return _level(mk, cur)
    if not cur or cur[0] is None:
        return None
    if cur[1] is None or cur[2] is None:
        return cur[0]
    q = devig(cur[1], cur[2])
    if q is None or not 0 < q < 1:
        return cur[0]
    if mk == "total" and sport in DISCRETE_TOTALS:
        return pois_lam(cur[0], q)                  # expected goals the line + price imply (5.5 o-135 ~ 6.5 u-135)
    sd = C.SPORTS[sport]["sd"] if mk == "spread" else C.SPORTS[sport]["sd_tot"]
    return cur[0] + sd * nppf(q) if mk == "total" else cur[0] - sd * nppf(q)


def lvl(mk, sport, cur, target):
    """How a market's model measures the line: 'price' = number with the price folded in, 'line' = the number alone."""
    return eff_level(mk, sport, cur) if target == "price" else _level(mk, cur)


def _level(mk, cur):
    if mk == "ml":                              # strength: home win % in 2-way markets; 50 + half of (home % - away %) in 3-way
        pr = ml_probs(cur)
        return 50 + (pr[0] - pr[1]) * 50 if pr else None
    return cur[0] if cur else None


def side_q(mk, cur, side):
    """No-vig chance of `side` winning its bet at these prices (3-way aware for soccer moneylines)."""
    if mk == "ml":
        pr = ml_probs(cur)
        return None if pr is None else (pr[0] if side == "home" else pr[1])
    qa = devig(cur[1], cur[2])
    return None if qa is None else (qa if side in ("home", "over") else 1 - qa)


def features(g, sport, mk, cp, cur, rating, fm, avg_total, t_iso, target="price"):
    """Feature vector for one game/market/checkpoint, given the market then and the time it was read."""
    L = _level(mk, cur)                         # the number itself (line size, favorite)
    E = lvl(mk, sport, cur, target)             # the level the model predicts moves of (price folded in, or not)
    if L is None or E is None:
        return None
    op = _open(g, mk, sport, target)
    move = (E - op) if op is not None else 0.0
    r = rating or {}
    maturity = min(r.get("games", 0), 20) / 20
    inj_then = news.inj_at(g, t_iso) if t_iso else (news.inj_first(g) or [0.0] * 4)
    inj_open = news.inj_first(g) or [0.0] * 4
    cp_d = [1.0 if cp == c else 0.0 for c in NUM_CP + OPEN_CP]
    if mk == "spread":
        m_now, m_open = fair.margin(fm, sport, g, r, inj_then), fair.margin(fm, sport, g, r, inj_open)
        gap = ((-m_now) - E) * maturity if m_now is not None else 0.0
        nw = (m_open - m_now) if m_now is not None and m_open is not None else 0.0    # + = home line should rise
        q = devig(cur[1], cur[2]) if cur[1] is not None and cur[2] is not None else None
        return [1.0, gap, nw, move, ((q - 0.5) * 10) if q is not None else 0.0, abs(L) / 10, 1.0 if L < 0 else 0.0] + cp_d
    if mk == "total":
        t_now, t_open = fair.total(fm, sport, g, r, inj_then), fair.total(fm, sport, g, r, inj_open)
        gap = (t_now - E) * maturity if t_now is not None else 0.0
        nw = (t_now - t_open) if t_now is not None and t_open is not None else 0.0
        q = devig(cur[1], cur[2]) if cur[1] is not None and cur[2] is not None else None
        return [1.0, gap, nw, move, ((q - 0.5) * 10) if q is not None else 0.0, ((L - avg_total) / 10) if avg_total else 0.0] + cp_d
    p_now, p_open = fair.home_prob(fm, sport, g, r, inj_then), fair.home_prob(fm, sport, g, r, inj_open)
    gap = (p_now * 100 - L) * maturity if p_now is not None else 0.0
    nw = (p_now - p_open) * 100 if p_now is not None and p_open is not None else 0.0
    return [1.0, gap, nw, move, abs(L - 50) / 10] + cp_d


def rows_for(games, sport, mk, ratings, fm, fm_at=None, target="price"):
    """Training rows from closed games: (date, x, y = close minus then, game, cp, market then)."""
    totals = [g["close"]["total"][0] for g in games if (g.get("close") or {}).get("total")]
    avg_total = sum(totals) / len(totals) if totals else None
    out = []
    for g in games:
        cl = norm(mk, (g.get("close") or {}).get(mk))
        yc = lvl(mk, sport, cl, target)
        if yc is None:
            continue
        for cp in C.CHECKPOINTS:
            if cp == "open" and sport in C.NO_ESPN_OPEN:
                s0 = g.get("snaps") or []
                if not (s0 and g.get("first_seen") and s0[0][0] > g["first_seen"]):
                    continue                        # only openers Cukey actually watched appear
                la, t_iso = {m: cur_of(s0[0], m) for m in MARKETS}, s0[0][0]
            else:
                la, t_iso = _line_at(g, cp)
            if not la or not la.get(mk):
                continue
            x = features(g, sport, mk, cp, la[mk], ratings.get(g["id"]), fm_at(g["start"][:10]) if fm_at else fm, avg_total, t_iso, target)
            if x is None:
                continue
            e0, e1 = eff_level(mk, sport, la[mk]), eff_level(mk, sport, cl)
            out.append(dict(date=g["start"][:10], x=x, y=yc - lvl(mk, sport, la[mk], target), g=g, cp=cp, cur=la[mk],
                            mat=min((ratings.get(g["id"]) or {}).get("games", 0), 20) / 20,
                            ax=(x[1] + (lvl(mk, sport, la[mk], target) - e0) * min((ratings.get(g["id"]) or {}).get("games", 0), 20) / 20) if e0 is not None else None,
                            ay=(e1 - e0) if e0 is not None and e1 is not None else None))
    return out, avg_total


def fit(rows):
    X = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows])
    lam = np.eye(X.shape[1]) * C.RIDGE
    lam[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + lam, X.T @ y)


def side_of(mk, pred):
    """Which side gains if the line moves as predicted (spread lines are the home team's number)."""
    if mk == "spread":
        return "away" if pred > 0 else "home"
    if mk == "ml":
        return "home" if pred > 0 else "away"
    return "over" if pred > 0 else "under"


def clv_of(mk, sport, side, cur, close):
    """No-vig CLV of taking `side` at `cur`, judged by the close (vig included: no move ~ -2.4%)."""
    close, cur = norm(mk, close), norm(mk, cur)
    if not close or close[1] is None or close[2] is None or not cur or cur[1] is None or cur[2] is None:
        return None
    a_side = side in ("home", "over")
    q_close = side_q(mk, close, side)
    if q_close is None or am_prob(cur[1] if a_side else cur[2]) is None:
        return None
    be = am_prob(cur[1] if a_side else cur[2])
    if mk == "ml":
        return q_close - be
    if mk == "total" and sport in DISCRETE_TOTALS and close[0] != cur[0]:
        lam = pois_lam(close[0], q_close if side == "over" else 1 - q_close)
        qo = _q_over(lam, cur[0])                   # the close, restated at our line
        return (qo if side == "over" else 1 - qo) - be
    sd = C.SPORTS[sport]["sd"] if mk == "spread" else C.SPORTS[sport]["sd_tot"]
    y = close[0] - cur[0]
    if mk == "spread":
        m = (-y) if side == "home" else y
    else:
        m = y if side == "over" else -y
    return ncdf(nppf(q_close) + m / sd) - be


def clv_ev(clv, price):
    """Expected profit per 1u from a CLV: the close says we win with prob q = break-even + CLV."""
    if clv is None or price is None:
        return None
    q = am_prob(price) + clv
    return q * (am_dec(price) - 1) - (1 - q)


def _ret(mk, side, r):
    """Units won betting 1u on `side` at the price read at this checkpoint (moneylines only; None otherwise / ungraded)."""
    if mk != "ml" or not r["cur"]:
        return None
    res = (r["g"].get("result") or {})
    if res.get("hs") is None:
        return None
    price = r["cur"][1] if side == "home" else r["cur"][2]
    if price is None:
        return None
    won = (res["hs"] > res["as"]) == (side == "home")
    return (am_dec(price) - 1) if won else -1.0


def threshold(sport, mk, target="line"):
    if sport == "nhl" and mk == "total":
        return C.SIGNAL_MIN_NHL_TOTAL_PRICE if target == "price" else C.SIGNAL_MIN_NHL_TOTAL
    return C.SIGNAL_MIN[mk]


def evaluate(rows, sport, mk, target="line"):
    """Walk-forward test over the last EVAL_DAYS days that have rows."""
    days = sorted({r["date"] for r in rows})
    test_days = days[-C.EVAL_DAYS_SPORT.get(sport, C.EVAL_DAYS):]
    preds = []
    for d in test_days:
        train = [r for r in rows if r["date"] < d]
        if len({r["g"]["id"] for r in train}) < C.MIN_TRAIN_GAMES:
            continue
        w = fit(train)
        for r in (r for r in rows if r["date"] == d):
            preds.append((r, float(np.dot(w, r["x"]))))
    if not preds:
        return None
    tau = threshold(sport, mk, target)
    sxy, sxx = sum(p * r["y"] for r, p in preds), sum(p * p for r, p in preds)
    trust = max(0.0, min(1.25, sxy / sxx)) if sxx > 0 and len(preds) >= 50 else None
    err_m = [abs(r["y"] - p) for r, p in preds]
    err_0 = [abs(r["y"]) for r, p in preds]
    calls = [(r, p) for r, p in preds if abs(p) >= tau]
    hits = [(math.copysign(1, p) == math.copysign(1, r["y"])) for r, p in calls if r["y"] != 0]
    if mk == "ml" and C.SPORTS[sport].get("tennis"):     # sides under the 20% floor are never bet, so they aren't tested
        calls = [(r, p) for r, p in calls if (side_q(mk, r["cur"], side_of(mk, p)) or 0) >= C.TENNIS_MIN_PROB]
    clvs, by_cp, by_day, gaps, moves, rets = [], {}, {}, [], [], []
    for r, p in calls:
        c = clv_of(mk, sport, side_of(mk, p), r["cur"], r["g"]["close"][mk])
        if c is None:
            continue
        rets.append(_ret(mk, side_of(mk, p), r))
        clvs.append(c)
        a_, b_ = _level(mk, norm(mk, r["g"]["close"][mk])), _level(mk, r["cur"])
        moves.append(abs(a_ - b_) if a_ is not None and b_ is not None else 0.0)
        gaps.append((abs(r["x"][1]), c))
        by_cp.setdefault(str(r["cp"]), []).append(c)
        by_day.setdefault(r["date"], []).append(c)
    cap = gap_cap(gaps)
    m = sum(clvs) / len(clvs) if clvs else None
    se = (np.std(clvs, ddof=1) / math.sqrt(len(clvs))) if len(clvs) > 2 else None
    p_real = ncdf(m / se) if (m is not None and se) else None
    # robustness: the edge must survive without its biggest line moves (top ~10%: stale or lookahead openers, late
    # news the model couldn't see). Calls in games whose line moved more than the 90th percentile are set aside.
    rob = None
    if len(clvs) >= 20:
        cut = float(np.percentile(moves, 90))
        keep = [c for c, mv in zip(clvs, moves) if mv <= cut]
        if len(keep) > 2:
            rm = sum(keep) / len(keep)
            rse = float(np.std(keep, ddof=1) / math.sqrt(len(keep)))
            rob = dict(n=len(keep), dropped=len(clvs) - len(keep), cut=round(cut, 2), clv=round(rm, 4),
                       p=round(ncdf(rm / rse), 4) if rse else None)
    def _st(v):
        m_ = sum(v) / len(v)
        se_ = float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 2 else None
        return dict(n=len(v), clv=round(m_, 4), se=round(se_, 4) if se_ else None, low=round(m_ - se_, 4) if se_ else None)
    cps = {k: _st(v) for k, v in by_cp.items()}
    # convergence: across ALL games (bet or not), the share of the gap to Cukey's fair line the market closes by tip
    # toward: of games whose line moved, the share that moved toward Cukey's number. trust: share of the predicted move that happened
    gy = {}
    for r, p in preds:
        e = gy.setdefault(str(r["cp"]), [0.0, 0.0, 0, 0, 0, 0.0, 0.0])
        e[5] += p * r["y"]; e[6] += p * p
        # agreement in price-adjusted points: where the market (number + price) went vs. where Cukey's number was
        mat = r.get("mat") or 0
        if not mat:
            continue
        if r.get("ay") is None or r.get("ax") is None:
            continue
        g = r["ax"] / mat                       # Cukey's number minus the price-adjusted market
        y = r["ay"] if abs(r["ay"]) > 1e-9 else 0.0
        if g:
            e[0] += y * g; e[1] += g * g; e[2] += 1
            if y:
                e[3] += 1
                e[4] += 1 if (y > 0) == (g > 0) else 0
    for k, (a, b, n, moved, tw, pxy, pxx) in gy.items():
        cps.setdefault(k, dict(n=0, clv=None, se=None, low=None))
        cps[k]["conv"] = round(a / b, 3) if b > 0 and n >= 30 else None
        cps[k]["games"] = n
        cps[k]["toward"] = round(tw / moved, 3) if moved >= 20 else None
        cps[k]["trust"] = round(max(0.0, min(1.25, pxy / pxx)), 3) if pxx > 0 and n >= 30 else None
    # lock time = the checkpoint whose CLV is best even after allowing for noise (mean minus one standard error)
    elig = [(k, v) for k, v in cps.items() if v["n"] >= C.SWEET_MIN_CALLS and v.get("low") is not None]
    late = C.LATE_LOCK_SPORTS.get(sport)
    if late is not None:      # Challenger / WTA 125: anything earlier than the late default needs 300+ calls and CLV > 0 after noise
        early = lambda k: k == "open" or k.startswith("o") or (k.isdigit() and int(k) > late)
        elig = [(k, v) for k, v in elig if not early(k) or (v["n"] >= C.EARLY_LOCK_MIN_CALLS and v["low"] > 0)]
        if not any(not early(k) for k, _ in elig):
            elig.append((str(late), cps.get(str(late)) or dict(n=0, low=-1)))
    sweet = max(elig, key=lambda kv: kv[1]["low"])[0] if elig else None
    return dict(n=len(preds), calls=len(calls), mae_model=round(float(np.mean(err_m)), 3), mae_naive=round(float(np.mean(err_0)), 3),
                hit=round(sum(hits) / len(hits), 4) if hits else None, clv=round(m, 4) if m is not None else None,
                clv_n=len(clvs), se=round(float(se), 4) if se else None,
                p=round(min(p_real, rob["p"]) if (rob and rob.get("p") is not None and p_real is not None) else p_real, 4) if p_real is not None else None,
                p_all=round(p_real, 4) if p_real is not None else None, robust=rob,
                roi=round(sum(x for x in rets if x is not None) / max(1, sum(1 for x in rets if x is not None)), 4) if any(x is not None for x in rets) else None,
                roi_n=sum(1 for x in rets if x is not None),
                by_cp=cps, sweet=sweet, cap=cap, trust=round(trust, 3) if trust is not None else None,
                daily=[dict(d=d, n=len(v), clv=round(sum(v) / len(v), 4)) for d, v in sorted(by_day.items())])


def gap_cap(rows):
    """From walk-forward calls [(|fair gap|, CLV)]: the gap past which calls stop beating the close.
    Only ever tries cutting the top 5-10% of gaps, and only if that tail is losing and cutting it lifts the CLV of
    the calls kept by +0.5% or more. Otherwise no cap: big gaps that win stay in."""
    if len(rows) < C.CAP_MIN_CALLS:
        return dict(measured=False, n=len(rows))
    rows = sorted(rows)
    base = sum(c for _, c in rows) / len(rows)
    best = None
    for q in (1 - C.CAP_MAX_CUT, 0.95):
        i = int(len(rows) * q)
        keep, tail = rows[:i], rows[i:]
        mk_, mt = sum(c for _, c in keep) / len(keep), sum(c for _, c in tail) / len(tail)
        if len(tail) < 20:
            continue
        if mt < 0 and mk_ - base >= 0.005 and (best is None or mk_ > best["clv_kept"]):
            best = dict(gap=round(rows[i][0], 2), clv_kept=round(mk_, 4), clv_tail=round(mt, 4), n_tail=len(tail))
    return dict(measured=True, n=len(rows), clv_all=round(base, 4), **(best or {"gap": None}))


def status(ev, n_games, sport=None):
    if n_games < C.MIN_TRAIN_GAMES or not ev:
        return "Learning"
    if sport in C.STRICT_SPORTS and ev.get("clv_n"):
        # Challenger / WTA 125: 300+ calls, CLV > 0 at 95% after the robustness check, and positive real-results ROI
        rob = ev.get("robust") or {}
        if ev["clv_n"] < C.STRICT_MIN_CALLS:
            return "Early"
        if (ev.get("p") or 0) >= 0.95 and (rob.get("clv") or 0) > 0 and (ev.get("roi") or 0) > 0:
            return "Proven"
        return "Low"
    if not ev.get("clv_n"):
        return "Quiet"          # trained, but it hasn't predicted any move big enough to act on
    p = ev.get("p") or 0                    # confidence after the robustness check (the lower of all bets / without big moves)
    rob = ev.get("robust") or {}
    if rob.get("clv") is not None and rob["clv"] <= 0 and ev["clv_n"] >= C.SMALL_SAMPLE_MIN:
        return "Low"                        # its edge depends on a few huge line moves: not trusted to bet
    if ev["clv_n"] < 100:
        # a small sample can still go active if the evidence is already very strong (low-volume markets like NCAAF)
        return "Medium" if ev["clv_n"] >= C.SMALL_SAMPLE_MIN and p >= C.SMALL_SAMPLE_CONF else "Early"
    return "Proven" if p >= 0.95 else "High" if p >= 0.85 else "Medium" if p >= 0.6 else "Low"


def train_sport(games, sport, ratings, fm=None, fm_at=None):
    """fm_at: the fair model as of each game's date (no hindsight). Training rows and the walk-forward test both use it."""
    out = {}
    for mk in MARKETS:
        if mk == "spread" and not C.SPORTS[sport]["spread"]:
            continue
        if mk != "ml" and C.SPORTS[sport].get("tennis"):
            continue                                # tennis: match winner only
        # spreads/totals: try predicting moves of the number alone and of the number with its price folded in;
        # each market keeps whichever its own walk-forward test trusts more (then the one that found more bets)
        best = None
        for target in (("line", "price") if mk != "ml" else ("line",)):
            rows, avg_total = rows_for(games, sport, mk, ratings, fm, fm_at, target)
            n_games = len({r["g"]["id"] for r in rows})
            res = dict(n_games=n_games, n_rows=len(rows), avg_total=avg_total, target=target,
                       by_source=dict(intraday=sum(1 for r in rows if r["cp"] != "open"), open=sum(1 for r in rows if r["cp"] == "open")))
            if n_games >= C.MIN_TRAIN_GAMES:
                w = fit(rows)
                res["weights"] = [round(float(v), 4) for v in w]
                res["eval"] = evaluate(rows, sport, mk, target)
            res["status"] = status(res.get("eval"), n_games, sport)
            ev = res.get("eval") or {}
            score = (round(min(ev.get("p") or 0.0, 0.99), 2), (ev.get("clv") or 0.0) * (ev.get("clv_n") or 0))   # confidence, then edge x volume
            if best is None or score > best[0]:
                best = (score, res)
        out[mk] = best[1]
    return out


def _trust(model):
    t = ((model or {}).get("eval") or {}).get("trust")
    return 1.0 if t is None else t


def predict_at(g, sport, mk, model, rating, cp, fm=None):
    """What the model would have said at a past checkpoint, from the line it would have seen then."""
    if not model or not model.get("weights"):
        return None
    la, t_iso = _line_at(g, cp)
    cur = norm(mk, (la or {}).get(mk))
    if not cur or cur[1] is None or cur[2] is None:
        return None
    x = features(g, sport, mk, cp, cur, rating, fm, model.get("avg_total"), t_iso, model.get("target", "line"))
    if x is None or len(x) != len(model["weights"]):
        return None
    pred = float(np.dot(model["weights"], x)) * _trust(model)
    side = side_of(mk, pred)
    a_side = side in ("home", "over")
    q_now = side_q(mk, cur, side)
    if q_now is None or am_prob(cur[1] if a_side else cur[2]) is None:
        return None
    be = am_prob(cur[1] if a_side else cur[2])
    if mk == "ml":
        exp = q_now + abs(pred) / 100 - be
    else:
        sd = C.SPORTS[sport]["sd"] if mk == "spread" else C.SPORTS[sport]["sd_tot"]
        exp = ncdf(nppf(q_now) + abs(pred) / sd) - be
    return dict(cp=cp, pred=round(pred, 2), side=side, line=cur[0], price=cur[1] if a_side else cur[2], cur=cur, exp_clv=round(exp, 4),
                gap=round(x[1], 2))


def predict_live(g, sport, mk, model, rating, now, fm=None, cp=None):
    """Prediction for an upcoming game at its current line, or None."""
    if not model or not model.get("weights") or not g.get("snaps"):
        return None
    s = g["snaps"][-1]
    cur = cur_of(s, mk)
    if not cur:
        return None
    hours = (parse_t(g["start"]) - now).total_seconds() / 3600
    if hours <= 0:
        return None
    if cp is None:
        cp = "open" if len(g["snaps"]) == 1 and g.get("first_seen") == s[0] else bucket(hours)
    x = features(g, sport, mk, cp, cur, rating, fm, model.get("avg_total"), now.isoformat(timespec="minutes"), model.get("target", "line"))
    if x is None or len(x) != len(model["weights"]):
        return None
    pred = float(np.dot(model["weights"], x)) * _trust(model)   # scaled by how much of its predicted moves really happen
    side = side_of(mk, pred)
    exp = None
    if cur[1] is not None and cur[2] is not None:
        a_side = side in ("home", "over")
        q_now = side_q(mk, cur, side)
        if q_now is None or am_prob(cur[1] if a_side else cur[2]) is None:
            return None
        be = am_prob(cur[1] if a_side else cur[2])
        if mk == "ml":
            exp = q_now + abs(pred) / 100 - be
        else:
            sd = C.SPORTS[sport]["sd"] if mk == "spread" else C.SPORTS[sport]["sd_tot"]
            exp = ncdf(nppf(q_now) + abs(pred) / sd) - be
    return dict(cp=cp, pred=round(pred, 2), side=side, line=cur[0], price=cur[1] if side in ("home", "over") else cur[2],
                cur=cur, exp_clv=round(exp, 4) if exp is not None else None, hours=round(hours, 1), gap=round(x[1], 2))
