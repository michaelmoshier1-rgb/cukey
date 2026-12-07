"""When each sport's lines open, so an "at open" market still gets a real clock time to lock.

Learned from openings Cukey watched (a game on the board with no line, then a line appeared): the usual day
(football: weekday, since a whole week's lines go up together; others: days before the game) and the time by
which ~75% of that day's lines are up, plus 15 minutes, rounded up to the 15-minute grid. Until it has seen 15
openings for a sport it uses typical times."""
from datetime import datetime, timedelta

from .util import ET, parse_t

MIN_SEEN = 15
DEFAULT = {   # ET. football: weekday the week's lines go up (6 = Sunday); others: days before the game
    "nfl":   dict(mode="weekday", day=6, clock="20:15"),
    "ncaaf": dict(mode="weekday", day=6, clock="16:15"),
    "nba":   dict(mode="offset", day=1, clock="21:15"),
    "ncaab": dict(mode="offset", day=1, clock="22:15"),
    "nhl":   dict(mode="offset", day=1, clock="21:15"),
    "epl":   dict(mode="offset", day=4, clock="10:15"),   # learned from real openings once Cukey has seen 15
    "atp":   dict(mode="offset", day=1, clock="21:45"),   # Kalshi lists the next day's matches in the evening
    "wta":   dict(mode="offset", day=1, clock="21:45"),
    "atpc":  dict(mode="offset", day=1, clock="21:45"),
    "wtac":  dict(mode="offset", day=1, clock="21:45"),
}


def _ceil15(m):
    return min(23 * 60 + 45, ((m + 14) // 15) * 15)


def learn(games, sport):
    base = dict(DEFAULT[sport])
    seen = []
    for g in games:
        s = g.get("snaps") or []
        if not s or not g.get("first_seen") or s[0][0] <= g["first_seen"]:
            continue
        ot = parse_t(s[0][0]).astimezone(ET)
        gd = parse_t(g["start"]).astimezone(ET).date()
        seen.append((ot, (gd - ot.date()).days))
    out = dict(base, n=len(seen), source="typical")
    if len(seen) < MIN_SEEN:
        return out
    if base["mode"] == "weekday":
        days = [ot.weekday() for ot, off in seen if off >= 1]
    else:
        days = [off for ot, off in seen if off >= 0]
    if not days:
        return out
    day = max(set(days), key=days.count)
    mins = sorted(ot.hour * 60 + ot.minute for ot, off in seen if (ot.weekday() if base["mode"] == "weekday" else off) == day)
    m75 = mins[min(len(mins) - 1, int(0.75 * len(mins)))]
    m = _ceil15(m75 + 15)
    out.update(day=day, clock=f"{m // 60:02d}:{m % 60:02d}", source="learned")
    return out


def slot(g, info):
    """Clock time this game's opening line should be locked at (ET, on the 15-minute grid)."""
    tip = parse_t(g["start"]).astimezone(ET)
    hh, mm = map(int, info["clock"].split(":"))
    if info["mode"] == "weekday":
        d = tip.date() - timedelta(days=1)
        while d.weekday() != info["day"]:
            d -= timedelta(days=1)
    else:
        d = tip.date() - timedelta(days=info["day"])
    t = datetime(d.year, d.month, d.day, hh, mm, tzinfo=ET)
    if t >= tip - timedelta(minutes=30):          # never later than half an hour before tip
        t = tip - timedelta(minutes=45)
        t = t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)
    return t


def describe(info):
    hh, mm = map(int, info["clock"].split(":"))
    clock = datetime(2026, 1, 1, hh, mm).strftime("%-I:%M %p")
    if info["mode"] == "weekday":
        return f"{clock} {['Mondays', 'Tuesdays', 'Wednesdays', 'Thursdays', 'Fridays', 'Saturdays', 'Sundays'][info['day']]}"
    return f"{clock} {'day of' if info['day'] == 0 else 'the night before' if info['day'] == 1 else str(info['day']) + ' days before'}"
