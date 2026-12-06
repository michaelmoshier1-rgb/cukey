import json, math, os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def now_et():
    return datetime.now(ET)


def parse_t(s):
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(ET)


def ymd(d):
    return d.strftime("%Y-%m-%d")


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def save(path, obj, compact=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        if compact:
            json.dump(obj, f, separators=(",", ":"))
        else:
            json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def num(x):
    try:
        s = str(x).strip().lower().lstrip("ou").replace("+", "")
        if s in ("pk", "pick", "even", "ev"):
            return 100.0 if "ev" in s else 0.0
        return float(s)
    except Exception:
        return None


def am_prob(a):
    """American odds -> implied probability. Anything between -100 and +100 isn't a real price: None."""
    try:
        a = float(a)
    except (TypeError, ValueError):
        return None
    if abs(a) < 100:
        return None
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def am_dec(a):
    if a is None or abs(a) < 100:
        return 2.0                      # not a real price: treat as even money
    return 1 + (a / 100 if a > 0 else 100 / -a)


def devig(a, b):
    pa, pb = am_prob(a), am_prob(b)
    if pa is None or pb is None or pa + pb <= 0:
        return None
    return pa / (pa + pb)


def ml_probs(cur):
    """No-vig (home, away) win % from a moneyline [None, home, away] or, in soccer, [None, home, away, draw].
    With a draw price it's 3-way: home + draw + away = 100%, so one team's win % isn't 1 minus the other's."""
    if not cur or cur[1] is None or cur[2] is None:
        return None
    ph, pa = am_prob(cur[1]), am_prob(cur[2])
    pd = am_prob(cur[3]) if len(cur) > 3 and cur[3] is not None else 0.0
    if ph is None or pa is None or pd is None or ph + pa + pd <= 0:
        return None
    t = ph + pa + pd
    return ph / t, pa / t


def ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def nppf(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    # Acklam's approximation
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
