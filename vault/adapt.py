"""Adaptive Bet Slip (NCAAB spreads and totals): the model learns from the market-agreement record, but only once there
is enough data to back each change. Until then everything runs exactly as set (RULES, MAX_GAP, 1 unit).

Every game we call at the open (agree.json, bet or not) tells us how far the line then moved toward our number.
From those graded calls, each market gets three adjustments, each with its own gate:

  1. TRUST -> MIN GAP. The share of our gap the market closes (slope of the move on our gap, gaps 2+ pts) is compared
     with the walk-forward test's share (the baseline the rules were set on). If the live slope differs from the
     baseline by 2+ standard errors with MIN_N graded calls over MIN_DAYS days, the minimum gap is rescaled so a bet
     still needs the same expected line move:  min gap = rule x baseline / adjusted slope, the adjusted slope only
     moving part way (n / (n + MIN_N)) toward the live one. Bounded, rounded to 0.5.
     Also: a bet-zone gap band whose line moves AWAY from us (150+ calls, 95% sure) stops being bet.
  2. FEATURE WEIGHTS. Each part of our number (efficiency margin, Elo, market rating, rest, injuries...) is checked:
     does the line move toward that part as much as toward the rest? Regression of the line move on every part's
     contribution. A part the market follows more (or less) than our weighting gets its weight scaled, only with
     FEAT_N calls and 2.5+ standard errors, part way, bounded 0.5x-1.5x.
  3. BET SIZE. Expected CLV for a gap (fit of opening-line CLV on our gap, every call). Once the live fit shows bigger
     gaps really earn more CLV (slope 2+ standard errors above 0, MIN_N calls, MIN_DAYS days), each bet is sized
     by its expected CLV against the average bet's (every call past the minimum gap), so the average bet stays about
     1 unit: 0.5u to 2.5u in 0.25 steps. Until then 1u.

Every activation or change is logged with its date (data/slip/adapt.json) and shown on the Models tab."""
import math
import os
from datetime import timedelta

import numpy as np

from . import config as C
from .util import load, parse_t, save

P = os.path.join(C.DATA, "slip", "adapt.json")
MIN_N = 300              # graded calls (gaps 2+ pts, bettable games) before trust or bet size can change
MIN_DAYS = 21            # ... spread over at least this many days
FEAT_N = 600             # graded calls (with parts recorded) before any feature weight can change
Z_TRUST, Z_FEAT, Z_STAKE = 2.0, 2.5, 2.0
GAP_FLOOR = 2.0          # calls with smaller gaps don't count toward trust / bet size (too close to the line to matter)
BOUNDS = {"spread": (2.5, 6.0), "total": (3.5, 7.5)}     # the minimum gap can only move within these
BAND_N, BAND_P = 150, 0.95
UNIT_MIN, UNIT_MAX, UNIT_STEP = 0.5, 2.5, 0.25
SIZE_CUSHION = 0.01      # sizing uses (expected CLV + 1%): keeps sizes smooth when expected CLV is near zero
LAM_MIN, LAM_MAX = 0.5, 1.5


def _calls(agree, mk):
    return sorted([c for c in (agree or {}).get("calls", {}).values() if c["sport"] == "ncaab" and c["mkt"] == mk
                   and c.get("toward") is not None and c.get("elig") is not False], key=lambda c: c["start"])


def _days(cs):
    return len({c["start"][:10] for c in cs})


def baseline_slope(md):
    """Share of our gap the market closed in the walk-forward test, gaps 2+ pts (what the rules were set on)."""
    gs = [g for g in (md or {}).get("gaps") or [] if g["lo"] >= GAP_FLOOR and g.get("conv") is not None]
    n = sum(g["games"] for g in gs)
    return sum(g["conv"] * g["games"] for g in gs) / n if n else None


def slope(cs):
    """Line move toward us per point of our gap (through the origin) and its standard error."""
    e = np.array([c["edge"] for c in cs], float)
    t = np.array([c["toward"] for c in cs], float)
    ee = float(e @ e)
    if len(cs) < 3 or ee <= 0:
        return None, None
    s = float(e @ t) / ee
    se = math.sqrt(float(((t - s * e) ** 2).sum()) / (len(cs) - 1) / ee)
    return s, se


def _rnd(x, step):
    return round(round(x / step) * step, 2)


def trust(mk, md, cs, rules):
    s0 = baseline_slope(md)
    use = [c for c in cs if c["edge"] >= GAP_FLOOR]
    n, days = len(use), _days(use)
    s, se = slope(use)
    out = dict(n=n, need=MIN_N, days=days, need_days=MIN_DAYS, base=round(s0, 3) if s0 is not None else None,
               live=round(s, 3) if s is not None else None, se=round(se, 3) if se is not None else None,
               rule_gap=rules[mk]["min_gap"], min_gap=rules[mk]["min_gap"], active=False)
    if s0 is None or s is None:
        out["status"] = f"Learning ({n}/{MIN_N} games)"
        return out
    if n < MIN_N or days < MIN_DAYS:
        out["status"] = f"Learning ({n}/{MIN_N} games, {days}/{MIN_DAYS} days)"
        return out
    if abs(s - s0) < Z_TRUST * se:
        out["status"] = "Holding: the market trusts us about as the test said"
        return out
    eff = max(0.02, s0 + (s - s0) * n / (n + MIN_N))
    lo, hi = BOUNDS[mk]
    mg = min(hi, max(lo, _rnd(rules[mk]["min_gap"] * s0 / eff, 0.5)))
    out.update(eff=round(eff, 3), min_gap=mg, active=mg != rules[mk]["min_gap"],
               status=f"Adjusted: market closes {eff * 100:.0f}% of our gap (test said {s0 * 100:.0f}%)")
    return out


def bands(mk, cs, min_gap, max_gap):
    """A bet-zone band (our gap at the open) whose line keeps moving away from us stops being bet: the cap drops to it."""
    from .agree import GAP_BANDS
    cap, rows = max_gap, []
    for lo, hi, lab in GAP_BANDS[mk]:
        if lo < min_gap and (hi or 99) <= min_gap:
            continue
        v = [c["toward"] for c in cs if lo <= c["edge"] < (hi or 99)]
        if len(v) < 3:
            continue
        m, se = float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v)))
        p_away = 0.5 * (1 + math.erf((-m / se) / math.sqrt(2))) if se > 0 else 0.5
        off = len(v) >= BAND_N and m < 0 and p_away >= BAND_P
        if off:
            cap = min(cap, float(lo))
        rows.append(dict(label=lab.replace(" (bet zone)", ""), n=len(v), move=round(m, 2), off=off))
    return cap, rows


def features(mk, cs, names):
    """Does the line follow each part of our number as much as the whole? Ridge regression of the home-side line move
    on each part's contribution and the opening line; multiplier = part's coefficient / the line's."""
    use = [c for c in cs if c.get("xc") and len(c["xc"]) == len(names) and c.get("close") and c["open"][0] is not None]
    n = len(use)
    rows = [dict(key=k, name=nm, mult=1.0, live=None, se=None, applied=False) for k, nm in names]
    out = dict(n=n, need=FEAT_N, rows=rows, active=False,
               status=f"Learning ({n}/{FEAT_N} games)" if n < FEAT_N else "Holding: every part pulls its weight")
    if n < FEAT_N:
        return out
    X, y = [], []
    for c in use:
        o, cl = c["open"][0], c["close"][0]
        if mk == "spread":                          # home margin the line implies: -line
            m0, dm = -o, -(cl - o)
        else:
            m0, dm = o, cl - o
        X.append(list(c["xc"]) + [-m0, 1.0])
        y.append(dm)
    X, y = np.array(X, float), np.array(y, float)
    k = X.shape[1]
    L = np.eye(k) * 1.0
    L[-1, -1] = 0.0
    A = np.linalg.inv(X.T @ X + L)
    b = A @ X.T @ y
    sig2 = float(((y - X @ b) ** 2).sum()) / max(1, n - k)
    se = np.sqrt(np.diag(A) * sig2)
    s_line = b[-2]                                  # how far the line moves per point of (our number - line), overall
    if s_line <= 0.02:
        out["status"] = "Holding: the market isn't following our number enough to split it by part"
        return out
    w = n / (n + FEAT_N)
    for i, r in enumerate(rows):
        if names[i][0] == "bias":                    # a constant: nothing to reweight
            continue
        lam, lse = b[i] / s_line, se[i] / s_line
        r.update(live=round(float(lam), 2), se=round(float(lse), 2))
        if abs(lam - 1) >= Z_FEAT * lse:
            r["mult"] = round(float(min(LAM_MAX, max(LAM_MIN, 1 + (lam - 1) * w))), 3)
            r["applied"] = r["mult"] != 1.0
    if any(r["applied"] for r in rows):
        out.update(active=True, status="Adjusted: " + ", ".join(f"{r['name']} x{r['mult']:g}" for r in rows if r["applied"]))
    return out


def stake(mk, cs, min_gap):
    """Expected CLV at the open for a gap: fit on every call with a 2+ pt gap. Bet size = expected CLV / that of a bet
    one point past the minimum gap, once bigger gaps are shown to earn more."""
    use = [c for c in cs if c["edge"] >= GAP_FLOOR and c.get("clv") is not None]
    n, days = len(use), _days(use)
    out = dict(n=n, need=MIN_N, days=days, need_days=MIN_DAYS, active=False, a=None, b=None, se_b=None, table=[])
    if n >= 30:
        X = np.array([[1.0, min(c["edge"], 12.0)] for c in use])
        y = np.array([c["clv"] for c in use])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        cov = np.linalg.inv(X.T @ X) * float(res @ res) / max(1, n - 2)
        out.update(a=round(float(coef[0]), 5), b=round(float(coef[1]), 5), se_b=round(float(math.sqrt(cov[1, 1])), 5))
    if n < MIN_N or days < MIN_DAYS:
        out["status"] = f"1 unit every bet: learning ({n}/{MIN_N} games, {days}/{MIN_DAYS} days)"
        return out
    if out["b"] is None or out["b"] < Z_STAKE * out["se_b"]:
        out["status"] = "1 unit every bet: bigger gaps aren't proven to earn more CLV yet"
        return out
    zone = [c["edge"] for c in use if c["edge"] >= min_gap]
    ref = float(np.mean([out["a"] + out["b"] * min(e, 12.0) for e in zone])) if zone else 0.0
    if ref <= 0:
        out["status"] = "1 unit every bet: the average bet's expected CLV isn't positive yet"
        return out
    out.update(active=True, ref=round(ref, 5), status="Sized by expected CLV")
    out["table"] = [dict(gap=g, clv=round(out["a"] + out["b"] * min(g, 12), 4), units=units_for(out, g))
                    for g in [min_gap, min_gap + 1, min_gap + 2, min_gap + 4, min_gap + 6]]
    return out


def units_for(st, gap):
    if not st or not st.get("active"):
        return 1.0
    e = st["a"] + st["b"] * min(gap, 12.0)
    return float(min(UNIT_MAX, max(UNIT_MIN, _rnd((e + SIZE_CUSHION) / (st["ref"] + SIZE_CUSHION), UNIT_STEP))))


def compute(agree, models, rules, max_gap, names, now):
    """-> {mk: {trust, bands, max_gap, features, stake, min_gap}} plus a dated log of every change."""
    st = load(P, {})
    log = st.get("log", [])
    out = {}
    for mk in ("spread", "total"):
        cs = _calls(agree, mk)
        tr = trust(mk, (models or {}).get(mk), cs, rules)
        cap, brows = bands(mk, cs, tr["min_gap"], max_gap[mk])
        ft = features(mk, cs, names[mk])
        sk = stake(mk, cs, tr["min_gap"])
        cur = dict(min_gap=tr["min_gap"], max_gap=cap, mults=[r["mult"] for r in ft["rows"]], sized=sk["active"])
        prev = (st.get("cur") or {}).get(mk)
        if prev is not None and prev != cur:
            log.append(dict(at=now.isoformat(timespec="minutes"), mkt=mk, was=prev, now=cur))
        out[mk] = dict(trust=tr, bands=brows, max_gap=cap, features=ft, stake=sk, min_gap=tr["min_gap"], cur=cur)
    st.update(cur={mk: out[mk]["cur"] for mk in out}, log=log[-200:], at=now.isoformat(timespec="minutes"))
    save(P, st)
    out["log"] = log[-30:]
    return out
