"""Phone push when bets lock, through ntfy (free app, no account): set the repo secret NTFY_TOPIC to your topic name."""
import os, urllib.request

from . import config as C
from .util import am_prob

PAGE = "https://michaelmoshier1-rgb.github.io/cukey/"


def _am(q):
    if q is None or not 0 < q < 1:
        return None
    return round(-100 * q / (1 - q)) if q >= 0.5 else round(100 * (1 - q) / q)


def _odds(x):
    return "" if x is None else (f"+{x:g}" if x > 0 else f"{x:g}")


def _line(b):
    if b["mkt"] == "ml":
        what = b["home"] if b["side"] == "home" else b["away"]
    elif b["mkt"] == "total":
        what = f"{'O' if b['side'] == 'over' else 'U'} {b['line']:g}"
    else:
        ln = b["line"] if b["side"] == "home" else -b["line"]
        what = f"{b['home'] if b['side'] == 'home' else b['away']} {'+' if ln > 0 else ''}{ln:g}"
    be = am_prob(b["price"])
    worst = _am(be + b["edge"] - b.get("min_clv", C.SIGNAL_MIN_EXP_CLV)) if be is not None and b.get("edge") is not None else None
    u = b.get("units") or 1
    return (f"{C.SPORTS[b['sport']]['label']} {b['game']}: {what} {_odds(b['price'])}" + (f" (min {_odds(worst)})" if worst is not None else "")
            + f" · {u:g}u")                                    # stake: 1u until Bet Slip's sizing is proven, then 0.5-2.5u


def bets_locked(new_bets, name="Cukey", page=PAGE, title=None):
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic or not new_bets:
        return False
    body = "\n".join(_line(b) for b in sorted(new_bets, key=lambda b: (b["start"], b["game"])))
    n = len(new_bets)
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), method="POST",
                                 headers={"Title": title(n) if title else f"{name}: {n} bet{'s' if n != 1 else ''} locked", "Tags": "cucumber",
                                          "Priority": "high", "Click": page})
    try:
        urllib.request.urlopen(req, timeout=15)
        return True
    except Exception as e:
        print("notify failed:", e)
        return False
